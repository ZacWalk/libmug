// This file is part of libmug.
// Copyright 2026  Zac Walker
// SPDX-License-Identifier: MIT

// Purpose: Pixel views, the geometry of affine maps and orientations, a plane turned as it is shown, and the
// luminance the detector reads - reduced by averaging areas in eighths of 256, as a shared scaler does it, from a
// packed picture's colour weighed to luma row by row, or from an NV12 or gray picture's own plane.

#include "libmug/image.h"

#include "network.h"

#include <algorithm>
#include <cmath>

namespace libmug
{
	namespace detail
	{
		image_view with_chroma(const image_view& image) noexcept
		{
			image_view result = image;
			if (image.format == pixel_format::nv12 && !image.chroma && image.pixels)
			{
				result.chroma = image.pixels + static_cast<std::ptrdiff_t>(image.height) * image.stride;
				result.chroma_stride = image.stride;
			}
			return result;
		}
	}

	bool image_view::valid() const noexcept
	{
		if (!pixels || width <= 0 || height <= 0) return false;

		switch (format)
		{
		case pixel_format::bgrx8:
		case pixel_format::bgra8: return stride >= static_cast<std::ptrdiff_t>(width) * 4;
		case pixel_format::gray8: return stride >= width;
		case pixel_format::nv12:
		{
			const auto planes = detail::with_chroma(*this);
			const auto min_chroma_stride = ((static_cast<std::ptrdiff_t>(width) + 1) / 2) * 2;
			return stride >= width && planes.chroma && planes.chroma_stride >= min_chroma_stride;
		}
		}

		return false;
	}

	image_view image_view::part(int x, int y, int part_width, int part_height) const noexcept
	{
		if (width <= 0 || height <= 0)
		{
			image_view empty = *this;
			empty.pixels = nullptr;
			empty.chroma = nullptr;
			empty.width = 0;
			empty.height = 0;
			return empty;
		}

		auto lx = static_cast<std::int64_t>(x);
		auto ly = static_cast<std::int64_t>(y);
		auto lw = static_cast<std::int64_t>(part_width);
		auto lh = static_cast<std::int64_t>(part_height);

		if (format == pixel_format::nv12)
		{
			lw += lx & 1;
			lh += ly & 1;
			lx &= ~std::int64_t{1};
			ly &= ~std::int64_t{1};
		}

		const auto max_w = static_cast<std::int64_t>(width);
		const auto max_h = static_cast<std::int64_t>(height);
		const auto left = static_cast<int>(std::clamp<std::int64_t>(lx, 0, max_w));
		const auto top = static_cast<int>(std::clamp<std::int64_t>(ly, 0, max_h));
		const auto right = static_cast<int>(std::clamp<std::int64_t>(lx + lw, left, max_w));
		const auto bottom = static_cast<int>(std::clamp<std::int64_t>(ly + lh, top, max_h));

		// The chroma plane is named before the picture is cut: one that followed the whole picture's luma does not
		// follow the part's.
		image_view result = detail::with_chroma(*this);
		result.width = right - left;
		result.height = bottom - top;

		if (result.width <= 0 || result.height <= 0)
		{
			result.pixels = nullptr;
			result.chroma = nullptr;
			result.width = 0;
			result.height = 0;
			return result;
		}

		const auto bytes_per_pixel = detail::is_packed(format) ? 4 : 1;
		result.pixels = pixels + static_cast<std::ptrdiff_t>(top) * stride +
		                static_cast<std::ptrdiff_t>(left) * bytes_per_pixel;
		if (format == pixel_format::nv12 && result.chroma)
			result.chroma = result.chroma + static_cast<std::ptrdiff_t>(top / 2) * result.chroma_stride + left;
		return result;
	}

	affine affine::after(const affine& first) const noexcept
	{
		const auto& a = m;
		const auto& b = first.m;
		return {{a[0] * b[0] + a[1] * b[3], a[0] * b[1] + a[1] * b[4], a[0] * b[2] + a[1] * b[5] + a[2],
		         a[3] * b[0] + a[4] * b[3], a[3] * b[1] + a[4] * b[4], a[3] * b[2] + a[4] * b[5] + a[5]}};
	}

	result<affine> affine::invert() const noexcept
	{
		const auto det = m[0] * m[4] - m[1] * m[3];
		if (!std::isfinite(det) || std::abs(det) < 1e-12) return error::degenerate;
		const auto a = m[4] / det;
		const auto b = -m[1] / det;
		const auto d = -m[3] / det;
		const auto e = m[0] / det;
		return affine{{a, b, -(a * m[2] + b * m[5]), d, e, -(d * m[2] + e * m[5])}};
	}

	extent upright_extent(const int width, const int height, const orientation o) noexcept
	{
		return swaps_axes(o) ? extent{height, width} : extent{width, height};
	}

	affine upright_map(const int width, const int height, const orientation o) noexcept
	{
		const auto w = static_cast<double>(width - 1);
		const auto h = static_cast<double>(height - 1);

		// Each the EXIF meaning of the orientation: right_top's stored first row is the picture's right-hand side,
		// so its stored top-left pixel is shown top right.
		switch (o)
		{
		case orientation::top_right: return {{-1.0, 0.0, w, 0.0, 1.0, 0.0}};
		case orientation::bottom_right: return {{-1.0, 0.0, w, 0.0, -1.0, h}};
		case orientation::bottom_left: return {{1.0, 0.0, 0.0, 0.0, -1.0, h}};
		case orientation::left_top: return {{0.0, 1.0, 0.0, 1.0, 0.0, 0.0}};
		case orientation::right_top: return {{0.0, -1.0, h, 1.0, 0.0, 0.0}};
		case orientation::right_bottom: return {{0.0, -1.0, h, -1.0, 0.0, w}};
		case orientation::left_bottom: return {{0.0, 1.0, 0.0, -1.0, 0.0, w}};
		default: return {};
		}
	}

	result<void> orient_plane(const std::span<const std::uint8_t> plane, const int width, const int height,
	                          const orientation o, std::vector<std::uint8_t>& shown)
	{
		if (width <= 0 || height <= 0 || plane.size() < static_cast<std::size_t>(width) * height)
			return error::invalid_argument;

		// Where stored pixel (x, y) is shown: upright x = ax x + bx y + cx, upright y = ay x + by y + cy.
		struct mapping
		{
			int ax, bx, cx;
			int ay, by, cy;
		};

		const auto w = width;
		const auto h = height;
		const auto m = [&]() -> mapping
		{
			switch (o)
			{
			case orientation::top_right: return {-1, 0, w - 1, 0, 1, 0};
			case orientation::bottom_right: return {-1, 0, w - 1, 0, -1, h - 1};
			case orientation::bottom_left: return {1, 0, 0, 0, -1, h - 1};
			case orientation::left_top: return {0, 1, 0, 1, 0, 0};
			case orientation::right_top: return {0, -1, h - 1, 1, 0, 0};
			case orientation::right_bottom: return {0, -1, h - 1, -1, 0, w - 1};
			case orientation::left_bottom: return {0, 1, 0, -1, 0, w - 1};
			default: return {1, 0, 0, 0, 1, 0};
			}
		}();

		const auto upright_width = upright_extent(w, h, o).width;
		shown.resize(static_cast<std::size_t>(w) * h);

		for (auto y = 0; y < h; ++y)
		{
			const auto* const row = plane.data() + static_cast<std::size_t>(y) * w;

			for (auto x = 0; x < w; ++x)
			{
				const auto ux = m.ax * x + m.bx * y + m.cx;
				const auto uy = m.ay * x + m.by * y + m.cy;
				shown[static_cast<std::size_t>(uy) * upright_width + ux] = row[x];
			}
		}

		return {};
	}

	namespace detail
	{
		// The source samples one output sample of an area reduction averages, and the weight of each in 256ths:
		// cumulative coverage rounded to whole 256ths, so the weights of one output always sum to 256.
		struct span
		{
			int first = 0;
			std::vector<std::uint16_t> weights;
		};

		std::vector<span> area_spans(const int source_count, const int destination_count)
		{
			std::vector<span> spans;
			spans.reserve(static_cast<std::size_t>(destination_count));
			const auto scale = static_cast<double>(source_count) / destination_count;

			for (auto i = 0; i < destination_count; ++i)
			{
				const auto start = i * scale;
				const auto end = (i + 1) * scale;
				const auto first = std::clamp(static_cast<int>(start), 0, source_count - 1);
				const auto last = std::clamp(static_cast<int>(std::ceil(end)) - 1, first, source_count - 1);
				span sample{first, {}};
				auto previous = 0;

				for (auto j = first; j <= last; ++j)
				{
					const auto edge = std::min(end, static_cast<double>(j + 1));
					const auto covered = std::clamp((edge - start) / (end - start), 0.0, 1.0);
					const auto cumulative = j == last ? 256
					                                  : std::clamp(static_cast<int>(std::lround(covered * 256.0)),
					                                               previous, 256);
					sample.weights.emplace_back(static_cast<std::uint16_t>(cumulative - previous));
					previous = cumulative;
				}

				spans.emplace_back(std::move(sample));
			}

			return spans;
		}

		// Luma reduced to width by height: each output row's source rows weighed and summed down the columns, then
		// each output sample's columns across the row, each pass rounded to bytes. A packed row is weighed to luma
		// as it is read.
		result<void> reduce_luma(const image_view& image, const int width, const int height,
		                         std::vector<std::uint8_t>& plane, std::vector<std::uint8_t>& row_luma,
		                         std::vector<std::uint16_t>& accumulated, std::vector<std::uint8_t>& reduced)
		{
			if (!image.valid()) return error::invalid_view;
			if (width <= 0 || height <= 0 || width > image.width || height > image.height)
				return error::invalid_argument;

			const auto packed = is_packed(image.format);
			const auto horizontal = area_spans(image.width, width);
			const auto vertical = area_spans(image.height, height);
			const auto source_width = static_cast<std::size_t>(image.width);
			plane.resize(static_cast<std::size_t>(width) * height);
			accumulated.resize(source_width);
			reduced.resize(source_width);
			if (packed) row_luma.resize(source_width);

			const auto source_row = [&](const int y) -> const std::uint8_t*
			{
				const auto* const row = image.pixels + static_cast<std::ptrdiff_t>(y) * image.stride;
				if (!packed) return row;
				bgrx_to_luma(row, source_width, row_luma.data());
				return row_luma.data();
			};

			for (auto y = 0; y < height; ++y)
			{
				std::ranges::fill(accumulated, std::uint16_t{0});
				const auto& rows = vertical[static_cast<std::size_t>(y)];

				for (std::size_t k = 0; k < rows.weights.size(); ++k)
				{
					accumulate_row(source_row(rows.first + static_cast<int>(k)), rows.weights[k], accumulated.data(),
					               source_width);
				}

				for (std::size_t x = 0; x < source_width; ++x)
					reduced[x] = static_cast<std::uint8_t>((accumulated[x] + 128) >> 8);

				auto* const output = plane.data() + static_cast<std::size_t>(y) * width;
				for (auto x = 0; x < width; ++x)
				{
					const auto& columns = horizontal[static_cast<std::size_t>(x)];
					std::uint32_t sum = 0;
					for (std::size_t k = 0; k < columns.weights.size(); ++k)
						sum += static_cast<std::uint32_t>(reduced[static_cast<std::size_t>(columns.first) + k]) *
						       columns.weights[k];
					output[x] = static_cast<std::uint8_t>((sum + 128) >> 8);
				}
			}

			// Video's 16 to 235 brought to 0 to 255, so one picture reads alike however it was coded.
			if (image.limited_range && !packed)
			{
				for (auto& sample : plane)
					sample = static_cast<std::uint8_t>(
						std::clamp(((static_cast<int>(sample) - 16) * 255 + 109) / 219, 0, 255));
			}

			return {};
		}
	}

	result<void> reduce_luma(const image_view& image, const int width, const int height,
	                         std::vector<std::uint8_t>& plane)
	{
		std::vector<std::uint8_t> row_luma;
		std::vector<std::uint16_t> accumulated;
		std::vector<std::uint8_t> reduced;
		return detail::reduce_luma(image, width, height, plane, row_luma, accumulated, reduced);
	}
}
