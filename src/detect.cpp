// This file is part of libmug.
// Copyright 2026  Zac Walker
// SPDX-License-Identifier: MIT

// Purpose: The face detector - YuNet, libfacedetection's network and weights, run on libmug's kernels - from a
// picture's luminance, reduced and turned upright, to faces in the picture's upright pixels; and the template fit,
// which recognition crops by and a detection-only build keeps. Owned by docs/design.md#detection.
//
// The network is libfacedetection's as its Highway detector runs it: a first layer over each pixel's 3x3
// neighbourhood at every other pixel, then pairs of a pointwise and a depthwise convolution, four max pools to
// strides of 8, 16 and 32, a feature pyramid adding each level to the one above, and at each level four heads -
// face, objectness, box and landmarks - each its own pair. Two things are libmug's own. Its first layer reads
// luminance: libfacedetection's reads blue, green and red, but a grey pixel is all three alike, so the three weights
// of each tap are summed into one and the layer reads nine samples instead of 27. And the four heads of a level -
// 1, 1, 4 and 10 channels - are one pointwise layer of 16 outputs and one depthwise layer of 16 channels, which
// compute exactly what the eight layers do.

#include "libmug/detect.h"

#include "network.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <string>

namespace libmug
{
	namespace
	{
		using namespace detail;

		constexpr int layer_count = 53;

		// libfacedetection's own bounds on candidates and on how far two may overlap.
		constexpr float overlap_limit = 0.45f;
		constexpr std::size_t top_k = 1000;
		constexpr std::size_t keep_top_k = 512;

		// Each level's head layers, by the index of their pointwise layer; each depthwise layer follows its own.
		// The merged head's channels are face, objectness, the box's four and the landmarks' ten, in that order.
		struct level_heads
		{
			int face;
			int objectness;
			int box;
			int landmarks;
		};

		constexpr std::array<level_heads, 3> heads{{{29, 41, 35, 47}, {31, 43, 37, 49}, {33, 45, 39, 51}}};
		// The feature pyramid's pair of each level, by the index of its pointwise layer.
		constexpr std::array<int, 3> laterals{23, 25, 27};
		constexpr int head_channels = 16;

		struct yunet
		{
			bool ready = false;
			pointwise_weights first;
			std::array<pointwise_weights, layer_count> pointwise;
			std::array<depthwise_weights, layer_count> depthwise;
			std::array<pointwise_weights, 3> head_pointwise;
			std::array<depthwise_weights, 3> head_depthwise;
		};

		yunet load()
		{
			yunet net;
			blob b;
			if (!b.read(models::yunet, models::yunet_size)) return net;

			const auto* const table = b.find("layers");
			std::array<std::int32_t, layer_count * 4> rows{};
			if (!table || !read_ints(*table, rows)) return net;

			std::array<std::vector<float>, layer_count> weights;
			std::array<std::vector<float>, layer_count> biases;

			for (auto i = 0; i < layer_count; ++i)
			{
				const auto depthwise = rows[i * 4] == 1;
				const auto in = rows[i * 4 + 1];
				const auto out = rows[i * 4 + 2];

				// Layer 0 is pointwise; then pointwise and depthwise alternate, each depthwise over its pair's outputs.
				if (in <= 0 || out <= 0 || depthwise != (i > 0 && i % 2 == 0)) return net;
				if (depthwise && (in != out || rows[(i - 1) * 4 + 2] != in)) return net;

				const auto prefix = "L" + std::to_string(i);
				const auto* const w = b.find(prefix + ".weight");
				const auto* const bias = b.find(prefix + ".bias");
				if (!w || !bias) return net;

				weights[i].resize(static_cast<std::size_t>(depthwise ? 9 * in : in * out));
				biases[i].resize(static_cast<std::size_t>(out));
				if (!read_floats(*w, weights[i]) || !read_floats(*bias, biases[i])) return net;
			}

			// The first layer's 32 inputs are each tap's blue, green and red, then five zeros.
			if (rows[1] != 32 || rows[2] != 16) return net;
			std::vector<float> fused(16 * 9);
			for (auto o = 0; o < 16; ++o)
			{
				for (auto t = 0; t < 9; ++t)
				{
					const auto* const tap = weights[0].data() + o * 32 + t * 3;
					fused[o * 9 + t] = tap[0] + tap[1] + tap[2];
				}
			}
			net.first.pack(9, 16, fused, biases[0], {});

			for (auto i = 1; i < layer_count; ++i)
			{
				const auto in = static_cast<std::size_t>(rows[i * 4 + 1]);
				const auto out = static_cast<std::size_t>(rows[i * 4 + 2]);
				if (i % 2 == 1) net.pointwise[i].pack(in, out, weights[i], biases[i], {});
				else net.depthwise[i].pack(in, weights[i], biases[i], {});
			}

			for (std::size_t level = 0; level < heads.size(); ++level)
			{
				const auto& h = heads[level];
				std::vector<float> pw(head_channels * 64);
				std::vector<float> pw_bias(head_channels);
				std::vector<float> dw(9 * head_channels);
				std::vector<float> dw_bias(head_channels);
				auto channel = 0;

				for (const auto layer : {h.face, h.objectness, h.box, h.landmarks})
				{
					const auto in = rows[layer * 4 + 1];
					const auto out = rows[layer * 4 + 2];
					if (in != 64 || channel + out > head_channels) return net;

					for (auto o = 0; o < out; ++o, ++channel)
					{
						std::copy_n(weights[layer].data() + o * 64, 64, pw.data() + channel * 64);
						pw_bias[channel] = biases[layer][o];
						for (auto t = 0; t < 9; ++t) dw[t * head_channels + channel] = weights[layer + 1][t * out + o];
						dw_bias[channel] = biases[layer + 1][o];
					}
				}

				if (channel != head_channels) return net;
				net.head_pointwise[level].pack(64, head_channels, pw, pw_bias, {});
				net.head_depthwise[level].pack(head_channels, dw, dw_bias, {});
			}

			net.ready = true;
			return net;
		}

		const yunet& network()
		{
			static const yunet net = load();
			return net;
		}

		// libfacedetection's pool: a 2x2 window at every other pixel, the output ceil((n - 3) / 2) + 1 long.
		int pooled(const int n)
		{
			return std::max(1, static_cast<int>(std::ceil((n - 3.0f) / 2.0f)) + 1);
		}

		struct candidate
		{
			float score = 0.0f;
			float xmin = 0.0f;
			float ymin = 0.0f;
			float xmax = 0.0f;
			float ymax = 0.0f;
			std::array<float, landmark_count * 2> marks{};
		};

		float overlap(const candidate& a, const candidate& b)
		{
			const auto width = std::min(a.xmax, b.xmax) - std::max(a.xmin, b.xmin);
			const auto height = std::min(a.ymax, b.ymax) - std::max(a.ymin, b.ymin);
			if (width <= 0.0f || height <= 0.0f) return 0.0f;

			const auto intersection = width * height;
			const auto combined = (a.xmax - a.xmin) * (a.ymax - a.ymin) + (b.xmax - b.xmin) * (b.ymax - b.ymin) -
			                      intersection;
			return combined > 0.0f ? intersection / combined : 0.0f;
		}

		float sigmoid(const float v)
		{
			const auto clamped = std::clamp(v, -88.3762626647949f, 88.3762626647949f);
			return 1.0f / (1.0f + std::exp(-clamped));
		}
	}

	struct face_detector::state
	{
		std::vector<std::uint8_t> stored;
		std::vector<std::uint8_t> upright;
		std::vector<std::uint8_t> row_luma;
		std::vector<std::uint16_t> accumulated;
		std::vector<std::uint8_t> reduced;
		buffer<float> columns;
		buffer<float> a;
		buffer<float> b;
		buffer<float> fb1;
		buffer<float> fb2;
		buffer<float> fb3;
		std::array<buffer<float>, 3> head;
		std::array<int, 3> head_height{};
		std::array<int, 3> head_width{};
		std::vector<candidate> candidates;
		std::vector<candidate> selected;

		// A pointwise layer then a depthwise one, in place in `x`, b holding what is between them.
		void pair(buffer<float>& x, const int height, const int width, const pointwise_weights& pw,
		          const depthwise_weights& dw, const activation act)
		{
			const auto pixels = static_cast<std::size_t>(height) * width;
			const auto out = pw.panels * panel_width;
			b.resize(pixels * out);
			pointwise(x.data(), pw.inputs, pixels, pw.inputs, pw.weights.data(), pw.panels, pw.bias.data(),
			          activation::none, nullptr, b.data(), out);
			x.resize(pixels * dw.stride);
			depthwise(b.data(), height, width, dw.stride, 1, dw.weights.data(), dw.bias.data(), act, nullptr, x.data(),
			          height, width);
		}

		// x, height by width by `channels`, pooled into a.
		void pool(const buffer<float>& x, int& height, int& width, const std::size_t channels)
		{
			const auto h = pooled(height);
			const auto w = pooled(width);
			a.resize(static_cast<std::size_t>(h) * w * channels);
			max_pool(x.data(), height, width, channels, a.data(), h, w);
			height = h;
			width = w;
		}

		void head_of(const std::size_t level, const buffer<float>& x, const int height, const int width,
		             const yunet& net)
		{
			const auto pixels = static_cast<std::size_t>(height) * width;
			const auto& pw = net.head_pointwise[level];
			const auto& dw = net.head_depthwise[level];
			b.resize(pixels * head_channels);
			pointwise(x.data(), pw.inputs, pixels, pw.inputs, pw.weights.data(), pw.panels, pw.bias.data(),
			          activation::none, nullptr, b.data(), head_channels);
			head[level].resize(pixels * head_channels);
			depthwise(b.data(), height, width, head_channels, 1, dw.weights.data(), dw.bias.data(), activation::none,
			          nullptr, head[level].data(), height, width);
			head_height[level] = height;
			head_width[level] = width;
		}

		// The network over an upright plane of luma, height by width, to its heads.
		void forward(const yunet& net, const std::uint8_t* plane, const int height, const int width)
		{
			// libfacedetection pads its input to multiples of 32, and its first layer reads every other pixel.
			const auto rows = ((height - 1) / 32 + 1) * 16;
			const auto cols = ((width - 1) / 32 + 1) * 16;

			// The first layer, a strip of rows at a time: each output's 3x3 neighbourhood of luma, zero past the
			// plane, times the layer's nine weights an output.
			a.resize(static_cast<std::size_t>(rows) * cols * panel_width);
			const auto strip = std::max(1, 8192 / cols);
			columns.resize(static_cast<std::size_t>(strip) * cols * 9);

			for (auto r0 = 0; r0 < rows; r0 += strip)
			{
				const auto count = std::min(strip, rows - r0);
				auto* col = columns.data();

				for (auto r = r0; r < r0 + count; ++r)
				{
					for (auto c = 0; c < cols; ++c)
					{
						for (auto fy = -1; fy <= 1; ++fy)
						{
							const auto y = 2 * r + fy;
							const auto in_rows = y >= 0 && y < height;
							for (auto fx = -1; fx <= 1; ++fx)
							{
								const auto x = 2 * c + fx;
								*col++ = in_rows && x >= 0 && x < width
								             ? static_cast<float>(plane[static_cast<std::size_t>(y) * width + x])
								             : 0.0f;
							}
						}
					}
				}

				pointwise(columns.data(), 9, static_cast<std::size_t>(count) * cols, 9, net.first.weights.data(), 1,
				          net.first.bias.data(), activation::relu, nullptr,
				          a.data() + static_cast<std::size_t>(r0) * cols * panel_width, panel_width);
			}

			auto h = rows;
			auto w = cols;
			const auto unit = [&](const int first)
			{
				pair(a, h, w, net.pointwise[first], net.depthwise[first + 1], activation::relu);
				pair(a, h, w, net.pointwise[first + 2], net.depthwise[first + 3], activation::relu);
			};

			pair(a, h, w, net.pointwise[1], net.depthwise[2], activation::relu);
			std::swap(a, fb1);
			pool(fb1, h, w, 16);
			unit(3);
			unit(7);
			std::swap(a, fb1);
			pool(fb1, h, w, 64);
			unit(11);
			std::swap(a, fb1);
			const auto h1 = h;
			const auto w1 = w;
			pool(fb1, h, w, 64);
			unit(15);
			std::swap(a, fb2);
			const auto h2 = h;
			const auto w2 = w;
			pool(fb2, h, w, 64);
			unit(19);
			std::swap(a, fb3);
			const auto h3 = h;
			const auto w3 = w;

			// The pyramid, from the top: each level's own pair after the level above is added to it.
			pair(fb3, h3, w3, net.pointwise[laterals[2]], net.depthwise[laterals[2] + 1], activation::relu);
			head_of(2, fb3, h3, w3, net);
			upsample_add(fb3.data(), w3, fb2.data(), h2, w2, 64, fb2.data());
			pair(fb2, h2, w2, net.pointwise[laterals[1]], net.depthwise[laterals[1] + 1], activation::relu);
			head_of(1, fb2, h2, w2, net);
			upsample_add(fb2.data(), w2, fb1.data(), h1, w1, 64, fb1.data());
			pair(fb1, h1, w1, net.pointwise[laterals[0]], net.depthwise[laterals[0] + 1], activation::relu);
			head_of(0, fb1, h1, w1, net);
		}

		// The heads' candidates at or above the floor, in the plane's pixels, then those libfacedetection keeps: by
		// score, at most top_k of them, none overlapping a better one by more than overlap_limit.
		void select(const int floor)
		{
			candidates.clear();
			selected.clear();

			for (std::size_t level = 0; level < heads.size(); ++level)
			{
				const auto stride = static_cast<float>(8 << level);
				const auto* const values = head[level].data();

				for (auto r = 0; r < head_height[level]; ++r)
				{
					for (auto c = 0; c < head_width[level]; ++c)
					{
						const auto* const v = values +
						                      (static_cast<std::size_t>(r) * head_width[level] + c) * head_channels;
						const auto score = std::sqrt(sigmoid(v[0]) * sigmoid(v[1]));
						if (!std::isfinite(score) || static_cast<int>(score * 100.0f) < floor) continue;

						const auto px = static_cast<float>(c) * stride;
						const auto py = static_cast<float>(r) * stride;
						const auto cx = v[2] * stride + px;
						const auto cy = v[3] * stride + py;
						const auto bw = std::exp(v[4]) * stride;
						const auto bh = std::exp(v[5]) * stride;

						candidate k;
						k.score = score;
						k.xmin = cx - bw / 2.0f;
						k.ymin = cy - bh / 2.0f;
						k.xmax = cx + bw / 2.0f;
						k.ymax = cy + bh / 2.0f;
						for (auto m = 0; m < landmark_count; ++m)
						{
							k.marks[m * 2] = v[6 + m * 2] * stride + px;
							k.marks[m * 2 + 1] = v[7 + m * 2] * stride + py;
						}

						const auto finite = std::isfinite(k.xmin) && std::isfinite(k.ymin) && std::isfinite(k.xmax) &&
						                    std::isfinite(k.ymax) && std::ranges::all_of(k.marks, [](const float f) {
							return std::isfinite(f);
						});
						if (finite && k.xmax > k.xmin && k.ymax > k.ymin) candidates.push_back(k);
					}
				}
			}

			std::ranges::stable_sort(candidates, std::greater{}, &candidate::score);
			if (candidates.size() > top_k) candidates.resize(top_k);

			for (const auto& k : candidates)
			{
				if (std::ranges::all_of(selected,
				                        [&k](const candidate& kept) { return overlap(k, kept) <= overlap_limit; }))
				{
					selected.push_back(k);
					if (selected.size() >= keep_top_k) break;
				}
			}
		}
	};

	face_detector::face_detector() : _state(std::make_unique<state>())
	{
	}
	face_detector::~face_detector() = default;
	face_detector::face_detector(face_detector&&) noexcept = default;
	face_detector& face_detector::operator=(face_detector&&) noexcept = default;

	result<face_set> face_detector::detect(const image_view& image, const detect_options& options)
	{
		if (!image.valid()) return error::invalid_view;

		const auto& net = network();
		if (!net.ready) return error::damaged_model;
		if (!_state) _state = std::make_unique<state>();

		face_set found;
		auto& s = *_state;
		found.shown = upright_extent(image.width, image.height, image.orientation);

		auto width = image.width;
		auto height = image.height;
		if (const auto long_edge = std::max(width, height); options.edge > 0 && long_edge > options.edge)
		{
			const auto ratio = static_cast<double>(options.edge) / long_edge;
			width = std::max(1, static_cast<int>(image.width * ratio));
			height = std::max(1, static_cast<int>(image.height * ratio));
		}

		if (const auto reduced = detail::reduce_luma(image, width, height, s.stored, s.row_luma, s.accumulated,
		                                             s.reduced);
		    !reduced)
			return reduced.error();

		// Turned once the plane is small: the network finds upright faces. An orientation outside 1 to 8 is upright.
		const auto input = upright_extent(width, height, image.orientation);
		const auto* plane = s.stored.data();
		if (image.orientation >= orientation::top_right && image.orientation <= orientation::left_bottom)
		{
			if (const auto turned = orient_plane(s.stored, width, height, image.orientation, s.upright); !turned)
				return turned.error();
			plane = s.upright.data();
		}

		s.forward(net, plane, input.height, input.width);
		s.select(options.confidence);

		const auto scale_x = static_cast<double>(found.shown.width) / input.width;
		const auto scale_y = static_cast<double>(found.shown.height) / input.height;
		const auto min_edge = std::min(found.shown.width, found.shown.height) * options.min_face_edge;
		found.faces.reserve(s.selected.size());

		for (const auto& k : s.selected)
		{
			face f;
			f.confidence = static_cast<int>(k.score * 100.0f);
			f.bounds = {k.xmin * scale_x, k.ymin * scale_y, (k.xmax - k.xmin) * scale_x, (k.ymax - k.ymin) * scale_y};
			if (f.bounds.width < min_edge || f.bounds.height < min_edge) continue;

			for (auto m = 0; m < landmark_count; ++m)
				f.marks[m] = {k.marks[m * 2] * scale_x, k.marks[m * 2 + 1] * scale_y};
			found.faces.push_back(f);
		}

		order_faces(found.faces);
		return found;
	}

	void order_faces(std::vector<face>& faces)
	{
		std::ranges::sort(faces, [](const face& a, const face& b)
		{
			// Whole pixels first, so two boxes a fraction apart do not swap when a picture is read at another size.
			const auto ax = std::lround(a.bounds.x);
			const auto bx = std::lround(b.bounds.x);
			if (ax != bx) return ax < bx;

			const auto ay = std::lround(a.bounds.y);
			const auto by = std::lround(b.bounds.y);
			if (ay != by) return ay < by;

			const auto aw = std::lround(a.bounds.width);
			const auto bw = std::lround(b.bounds.width);
			if (aw != bw) return aw > bw;

			const auto ah = std::lround(a.bounds.height);
			const auto bh = std::lround(b.bounds.height);
			if (ah != bh) return ah > bh;

			return a.confidence > b.confidence;
		});
	}

	result<affine> template_fit(const landmarks& marks)
	{
		// SFace's reference landmarks in its 112-pixel crop - ArcFace's - and their mean as OpenCV's
		// FaceRecognizerSF rounds it, which its fit carries the landmarks' mean onto.
		static constexpr std::array<point, landmark_count> reference{point{38.2946, 51.6963}, point{73.5318, 51.5014},
		                                                             point{56.0252, 71.7366}, point{41.5493, 92.3655},
		                                                             point{70.7299, 92.2041}};
		static constexpr point reference_mean{56.0262, 71.9008};

		point mean{0.0, 0.0};
		for (const auto& p : marks)
		{
			mean.x += p.x / landmark_count;
			mean.y += p.y / landmark_count;
		}

		// The least-squares similarity in closed form: the rotation and scale Umeyama's method finds for five points
		// that are not collinear, without its SVD.
		auto along = 0.0;
		auto across = 0.0;
		auto spread = 0.0;

		for (auto i = 0; i < landmark_count; ++i)
		{
			const auto px = marks[i].x - mean.x;
			const auto py = marks[i].y - mean.y;
			const auto qx = reference[i].x - reference_mean.x;
			const auto qy = reference[i].y - reference_mean.y;
			along += qx * px + qy * py;
			across += qy * px - qx * py;
			spread += px * px + py * py;
		}

		if (!(spread > 0.0) || !std::isfinite(spread)) return error::degenerate;

		const auto a = along / spread;
		const auto b = across / spread;
		return affine{
			{a, -b, reference_mean.x - (a * mean.x - b * mean.y), b, a, reference_mean.y - (b * mean.x + a * mean.y)}};
	}
}
