// This file is part of libmug.
// Copyright 2026  Zac Walker
// SPDX-License-Identifier: MIT

// Purpose: Recognising a face - the crop sampled, through detect.cpp's template_fit, as OpenCV's FaceRecognizerSF
// samples it, and SFace, the OpenCV Zoo's network, run on libmug's kernels from the weights tools/models.py stores -
// and the model id. Owned by docs/design.md#recognition.
//
// SFace's first layer is a 3x3 convolution over the crop's red, green and blue, brought into the network's range,
// computed as each pixel's 27 neighbouring samples times its weights; then 13 pairs of a depthwise and a pointwise
// convolution, each with its PReLU, to 7 by 7 by 1024, and a fully connected layer to 128 values. The pointwise
// layers' 8-bit weights are expanded to single precision as the network is read, and the fully connected layer's
// 4-bit ones are read as they are stored.

#include "libmug/embed.h"

#include "network.h"

#include <algorithm>
#include <cmath>
#include <string>

namespace libmug
{
	namespace
	{
		using namespace detail;

		// What a vector depends on beyond the two networks' weights: how libmug finds, aligns, samples and prepares
		// a face. Moved whenever any of them changes, so vectors made the old way are compared with nothing.
		constexpr std::uint32_t pipeline_version = 1;

		// The kinds of layer tools/models.py's table names.
		enum class kind : std::int32_t
		{
			input_conv = 0,
			depthwise = 1,
			pointwise = 2,
			fully_connected = 3,
		};

		struct sface_layer
		{
			kind type = kind::pointwise;
			int inputs = 0;
			int outputs = 0;
			int stride = 1;
			int pad = 0;
			pointwise_weights pointwise;
			depthwise_weights depthwise;
			q4_values q4;
			std::vector<float> bias;
		};

		struct sface
		{
			bool ready = false;
			float subtract = 0.0f;
			float multiply = 1.0f;
			std::vector<sface_layer> layers;
		};

		sface load()
		{
			sface net;
			blob b;
			if (!b.read(models::sface, models::sface_size)) return net;

			const auto* const input = b.find("input");
			std::array<float, 2> range{};
			if (!input || !read_floats(*input, range)) return net;
			net.subtract = range[0];
			net.multiply = range[1];

			const auto* const table = b.find("layers");
			if (!table || table->rank != 2 || table->dim(1) != 6) return net;
			const auto count = table->dim(0);
			std::vector<std::int32_t> rows(static_cast<std::size_t>(count) * 6);
			if (!read_ints(*table, rows)) return net;

			auto size = crop_extent;
			auto channels = 3;
			net.layers.resize(count);

			for (std::uint32_t i = 0; i < count; ++i)
			{
				const auto* const row = rows.data() + i * 6;
				auto& layer = net.layers[i];
				layer.type = static_cast<kind>(row[0]);
				layer.inputs = row[1];
				layer.outputs = row[2];
				layer.stride = row[4];
				layer.pad = row[5];

				const auto prefix = "L" + std::to_string(i);
				const auto* const w = b.find(prefix + ".weight");
				const auto* const bias = b.find(prefix + ".bias");
				const auto* const slope = b.find(prefix + ".slope");
				if (!w || !bias || layer.inputs <= 0 || layer.outputs <= 0) return net;

				const auto in = static_cast<std::size_t>(layer.inputs);
				const auto out = static_cast<std::size_t>(layer.outputs);
				layer.bias.resize(out);
				if (!read_floats(*bias, layer.bias)) return net;

				std::vector<float> slopes;
				if (layer.type != kind::fully_connected)
				{
					slopes.resize(out);
					if (!slope || !read_floats(*slope, slopes)) return net;
				}

				// Each layer reads what the one before it wrote, as the table states it.
				const auto chained = layer.type == kind::fully_connected ? layer.inputs == size * size * channels
				                                                         : layer.inputs == channels;
				if (!chained) return net;

				switch (layer.type)
				{
				case kind::input_conv:
				{
					// [tap][input][output] as a product's [output][tap and input].
					if (i != 0 || in != 3 || row[3] != 3 || layer.stride < 1 || layer.pad < 0 || layer.pad > 1)
						return net;
					std::vector<float> taps(27 * out);
					if (!read_floats(*w, taps)) return net;
					std::vector<float> by_output(27 * out);
					for (std::size_t k = 0; k < 27; ++k)
					{
						for (std::size_t o = 0; o < out; ++o) by_output[o * 27 + k] = taps[k * out + o];
					}
					layer.pointwise.pack(27, out, by_output, layer.bias, slopes);
					size = (size + 2 * layer.pad - 3) / layer.stride + 1;
					break;
				}
				case kind::depthwise:
				{
					if (in != out || row[3] != 3 || layer.pad != 1 || (layer.stride != 1 && layer.stride != 2))
						return net;
					std::vector<float> taps(9 * out);
					if (!read_floats(*w, taps)) return net;
					layer.depthwise.pack(out, taps, layer.bias, slopes);
					size = (size + 2 - 3) / layer.stride + 1;
					break;
				}
				case kind::pointwise:
				{
					if (row[3] != 1 || layer.stride != 1 || layer.pad != 0) return net;
					std::vector<float> values(in * out);
					if (!read_q8(*w, out, in, values)) return net;
					layer.pointwise.pack(in, out, values, layer.bias, slopes);
					break;
				}
				case kind::fully_connected:
				{
					if (i + 1 != count || out != vector_size || !read_q4(*w, out, in, layer.q4)) return net;
					break;
				}
				default: return net;
				}

				channels = layer.outputs;
				if (size <= 0) return net;
			}

			if (net.layers.empty() || net.layers.front().type != kind::input_conv ||
			    net.layers.back().type != kind::fully_connected)
				return net;

			net.ready = true;
			return net;
		}

		const sface& network()
		{
			static const sface net = load();
			return net;
		}

		// A crop pixel's colour, red, green and blue, at stored pixel (x, y), or nothing past the picture. An NV12
		// view's chroma plane is named, as with_chroma names it.
		bool pixel_rgb(const image_view& image, const int x, const int y, std::array<double, 3>& rgb)
		{
			if (x < 0 || y < 0 || x >= image.width || y >= image.height) return false;

			if (is_packed(image.format))
			{
				const auto* const p = image.pixels + static_cast<std::ptrdiff_t>(y) * image.stride + x * 4;
				rgb = {static_cast<double>(p[2]), static_cast<double>(p[1]), static_cast<double>(p[0])};
				return true;
			}

			double luma = image.pixels[static_cast<std::ptrdiff_t>(y) * image.stride + x];
			if (image.limited_range) luma = (luma - 16.0) * (255.0 / 219.0);

			if (image.format == pixel_format::gray8)
			{
				const auto v = std::clamp(std::round(luma), 0.0, 255.0);
				rgb = {v, v, v};
				return true;
			}

			// NV12: BT.601, each chroma sample shared by its two by two luma samples, as a JPEG's replicated chroma is.
			const auto* const pair = image.chroma + static_cast<std::ptrdiff_t>(y / 2) * image.chroma_stride +
			                         (x / 2) * 2;
			const auto scale = image.limited_range ? 255.0 / 224.0 : 1.0;
			const auto cb = (pair[0] - 128.0) * scale;
			const auto cr = (pair[1] - 128.0) * scale;
			rgb = {std::clamp(std::round(luma + 1.402 * cr), 0.0, 255.0),
			       std::clamp(std::round(luma - 0.344136 * cb - 0.714136 * cr), 0.0, 255.0),
			       std::clamp(std::round(luma + 1.772 * cb), 0.0, 255.0)};
			return true;
		}
	}

	result<void> sample_crop(const image_view& view, const affine& to_crop, const double max_outside,
	                         const std::span<std::uint8_t, crop_bytes> rgb)
	{
		if (!view.valid()) return error::invalid_view;

		const auto from_crop = to_crop.invert();
		if (!from_crop) return error::degenerate;

		const auto image = with_chroma(view);
		const auto last_x = image.width - 1;
		const auto last_y = image.height - 1;
		auto outside = 0;
		auto* out = rgb.data();
		std::array<double, 3> tap{};

		for (auto y = 0; y < crop_extent; ++y)
		{
			for (auto x = 0; x < crop_extent; ++x, out += 3)
			{
				// Pixel centres at whole coordinates, as OpenCV places them, and black past the edge, as its constant
				// border is.
				const auto p = from_crop->apply({static_cast<double>(x), static_cast<double>(y)});
				if (!std::isfinite(p.x) || !std::isfinite(p.y)) return error::degenerate;
				if (p.x < 0.0 || p.y < 0.0 || p.x > last_x || p.y > last_y) ++outside;

				const auto x0 = static_cast<int>(std::floor(p.x));
				const auto y0 = static_cast<int>(std::floor(p.y));
				const auto fx = p.x - x0;
				const auto fy = p.y - y0;

				struct weighted
				{
					int x;
					int y;
					double weight;
				};

				const std::array<weighted, 4> taps{weighted{x0, y0, (1.0 - fx) * (1.0 - fy)},
				                                   weighted{x0 + 1, y0, fx * (1.0 - fy)},
				                                   weighted{x0, y0 + 1, (1.0 - fx) * fy},
				                                   weighted{x0 + 1, y0 + 1, fx * fy}};

				std::array<double, 3> sum{};
				for (const auto& t : taps)
				{
					if (!pixel_rgb(image, t.x, t.y, tap)) continue;
					sum[0] += tap[0] * t.weight;
					sum[1] += tap[1] * t.weight;
					sum[2] += tap[2] * t.weight;
				}

				for (auto c = 0; c < 3; ++c)
					out[c] = static_cast<std::uint8_t>(std::clamp(std::lround(sum[c]), 0L, 255L));
			}
		}

		if (outside > max_outside * crop_extent * crop_extent) return error::outside;
		return {};
	}

	struct face_embedder::state
	{
		buffer<float> padded;
		buffer<float> columns;
		buffer<float> a;
		buffer<float> b;
		std::array<float, vector_size> values{};
		std::array<std::uint8_t, crop_bytes> crop{};
	};

	face_embedder::face_embedder() : _state(std::make_unique<state>())
	{
		network();
	}

	face_embedder::~face_embedder() = default;
	face_embedder::face_embedder(face_embedder&&) noexcept = default;
	face_embedder& face_embedder::operator=(face_embedder&&) noexcept = default;

	bool face_embedder::ready() const noexcept
	{
		return network().ready;
	}

	result<face_vector> face_embedder::embed(const std::span<const std::uint8_t, crop_bytes> rgb)
	{
		const auto& net = network();
		if (!net.ready) return error::damaged_model;
		if (!_state) _state = std::make_unique<state>();

		auto& s = *_state;
		const auto& first = net.layers.front();
		auto size = (crop_extent + 2 * first.pad - 3) / first.stride + 1;
		auto channels = first.pointwise.panels * panel_width;

		// The crop's red, green and blue brought into the network's range once, bordered by the layer's padding
		// of zeros, so each output's 3x3 neighbourhood is three runs of nine values.
		const std::size_t padded_extent = crop_extent + 2 * static_cast<std::size_t>(first.pad);
		s.padded.resize(padded_extent * padded_extent * 3);
		s.padded.fill(0.0f);

		for (auto y = 0; y < crop_extent; ++y)
		{
			const auto* const in = rgb.data() + static_cast<std::size_t>(y) * crop_extent * 3;
			auto* const out = s.padded.data() + ((y + first.pad) * padded_extent + first.pad) * 3;
			for (auto i = 0; i < crop_extent * 3; ++i)
				out[i] = (static_cast<float>(in[i]) - net.subtract) * net.multiply;
		}

		// The first layer, a strip of rows at a time.
		s.a.resize(static_cast<std::size_t>(size) * size * channels);
		const auto strip = std::max(1, 4096 / size);
		s.columns.resize(static_cast<std::size_t>(strip) * size * 27);

		for (auto r0 = 0; r0 < size; r0 += strip)
		{
			const auto count = std::min(strip, size - r0);
			auto* col = s.columns.data();

			for (auto r = r0; r < r0 + count; ++r)
			{
				for (auto c = 0; c < size; ++c)
				{
					for (auto ky = 0; ky < 3; ++ky)
					{
						const auto* const run = s.padded.data() +
						                        (static_cast<std::size_t>(r * first.stride + ky) * padded_extent +
						                         static_cast<std::size_t>(c) * first.stride) *
						                            3;
						col = std::copy_n(run, 9, col);
					}
				}
			}

			pointwise(s.columns.data(), 27, static_cast<std::size_t>(count) * size, 27, first.pointwise.weights.data(),
			          first.pointwise.panels, first.pointwise.bias.data(), activation::prelu,
			          first.pointwise.slopes.data(), s.a.data() + static_cast<std::size_t>(r0) * size * channels,
			          channels);
		}

		for (std::size_t i = 1; i < net.layers.size(); ++i)
		{
			const auto& layer = net.layers[i];
			const auto pixels = static_cast<std::size_t>(size) * size;

			if (layer.type == kind::depthwise)
			{
				const auto out = (size + 2 - 3) / layer.stride + 1;
				const auto& dw = layer.depthwise;
				s.b.resize(static_cast<std::size_t>(out) * out * dw.stride);
				depthwise(s.a.data(), size, size, dw.stride, layer.stride, dw.weights.data(), dw.bias.data(),
				          activation::prelu, dw.slopes.data(), s.b.data(), out, out);
				size = out;
				channels = dw.stride;
			}
			else if (layer.type == kind::pointwise)
			{
				const auto& pw = layer.pointwise;
				const auto out_channels = pw.panels * panel_width;
				s.b.resize(pixels * out_channels);
				pointwise(s.a.data(), channels, pixels, pw.inputs, pw.weights.data(), pw.panels, pw.bias.data(),
				          activation::prelu, pw.slopes.data(), s.b.data(), out_channels);
				channels = out_channels;
			}
			else
			{
				// The last convolution's channels are whole panels, so its pixels lie end to end as the fully
				// connected layer reads them.
				fully_connected_q4(s.a.data(), static_cast<std::size_t>(layer.inputs), layer.q4.values,
				                   layer.q4.steps.data(), vector_size, layer.bias.data(), s.values.data());
				break;
			}

			std::swap(s.a, s.b);
		}

		// Normalised once here, so every later comparison is a dot product.
		auto length = 0.0;
		for (const auto v : s.values)
		{
			if (!std::isfinite(v)) return error::not_finite;
			length += static_cast<double>(v) * v;
		}

		if (!(length > 0.0) || !std::isfinite(length)) return error::not_finite;

		face_vector vector{};
		const auto inverse = 1.0 / std::sqrt(length);
		for (auto i = 0; i < vector_size; ++i) vector[i] = static_cast<float>(s.values[i] * inverse);
		return vector;
	}

	result<face_vector> face_embedder::embed(const image_view& image, const landmarks& marks, const double max_outside)
	{
		if (!image.valid()) return error::invalid_view;
		if (!network().ready) return error::damaged_model;
		if (!_state) _state = std::make_unique<state>();

		const auto fit = template_fit(marks);
		if (!fit) return fit.error();

		const auto to_crop = fit->after(upright_map(image.width, image.height, image.orientation));
		if (const auto sampled = sample_crop(image, to_crop, max_outside, _state->crop); !sampled)
			return sampled.error();
		return embed(_state->crop);
	}

	std::uint32_t model_id() noexcept
	{
		const auto id = models::sface_hash ^ (models::yunet_hash * 0x9E3779B1u) ^ (pipeline_version * 0x85EBCA77u);
		return id == 0 ? 1u : id;
	}
}
