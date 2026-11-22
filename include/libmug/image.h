// This file is part of libmug.
// Copyright 2026  Zac Walker
// SPDX-License-Identifier: MIT

// Purpose: The pictures libmug reads and the geometry it answers in - a view of pixels the caller owns, packed
// blue, green and red, NV12 or one plane of luma, with the orientation it is shown in; points, rectangles and affine
// maps; where a picture's stored pixels are shown; and the plane of luminance the detector reads.

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace libmug
{
	// How a picture's stored pixels are turned to be shown, numbered as EXIF numbers it: top_left is upright, and
	// right_top - a phone's photograph held upright - stores the picture's right-hand side as its first row.
	enum class orientation : std::uint8_t
	{
		top_left = 1,
		top_right = 2,
		bottom_right = 3,
		bottom_left = 4,
		left_top = 5,
		right_top = 6,
		right_bottom = 7,
		left_bottom = 8,
	};

	// A quarter turn either way, which swaps a picture's width and height.
	constexpr bool swaps_axes(const orientation o) noexcept
	{
		return o >= orientation::left_top && o <= orientation::left_bottom;
	}

	enum class pixel_format : std::uint8_t
	{
		// Four bytes a pixel: blue, green, red, then one that carries no colour.
		bgrx8,
		// 4:2:0 YCbCr, BT.601: an 8-bit luma plane, then a plane of half as many rows of interleaved Cb, Cr pairs,
		// one pair for each two by two luma samples.
		nv12,
		// One 8-bit plane of luma.
		gray8,
	};

	// Pixels the caller owns, read and never written: height rows of width pixels, stride bytes apart, as stored -
	// not turned by their orientation.
	struct image_view
	{
		pixel_format format = pixel_format::bgrx8;
		int width = 0;
		int height = 0;
		const std::uint8_t* pixels = nullptr;
		std::ptrdiff_t stride = 0;
		// nv12: the chroma plane, its rows chroma_stride bytes apart.
		const std::uint8_t* chroma = nullptr;
		std::ptrdiff_t chroma_stride = 0;
		// nv12 and gray8: samples coded from 16 to 235, as video codes them, rather than from 0 to 255.
		bool limited_range = false;
		// How the stored pixels are shown.
		libmug::orientation orientation = libmug::orientation::top_left;

		// Pixels to read: a known format, a size above zero, and the planes it needs.
		bool valid() const noexcept;

		// The same pixels from stored (x, y), part_width by part_height of them, clipped to the picture, with the
		// same orientation; for nv12, from even coordinates, which its chroma needs. Empty where nothing is left.
		image_view part(int x, int y, int part_width, int part_height) const noexcept;
	};

	struct point
	{
		double x = 0.0;
		double y = 0.0;
	};

	struct rect
	{
		double x = 0.0;
		double y = 0.0;
		double width = 0.0;
		double height = 0.0;
	};

	struct extent
	{
		int width = 0;
		int height = 0;

		friend bool operator==(const extent&, const extent&) = default;
	};

	// An affine map of points, as rows: x' = m[0] x + m[1] y + m[2], y' = m[3] x + m[4] y + m[5].
	struct affine
	{
		std::array<double, 6> m{1.0, 0.0, 0.0, 0.0, 1.0, 0.0};

		point apply(const point p) const noexcept
		{
			return {m[0] * p.x + m[1] * p.y + m[2], m[3] * p.x + m[4] * p.y + m[5]};
		}

		// This map after `first`: first, then this.
		affine after(const affine& first) const noexcept;
		// None for a map that collapses the plane.
		std::optional<affine> invert() const noexcept;
	};

	// The size a picture of width by height stored pixels is shown at.
	extent upright_extent(int width, int height, orientation o) noexcept;

	// Where stored pixels are shown: the orientation as a map of pixel centres, from a picture width by height
	// pixels as stored to its upright pixels.
	affine upright_map(int width, int height, orientation o) noexcept;

	// One 8-bit plane, width by height as stored and rows packed, turned as it is shown. False for a plane shorter
	// than its size says.
	bool orient_plane(std::span<const std::uint8_t> plane, int width, int height, orientation o,
	                  std::vector<std::uint8_t>& shown);

	// The picture's luminance, full range, reduced by averaging its area to width by height in its stored
	// orientation, as one plane of rows packed: BT.601's weights of a packed picture's colour, and an NV12 or gray
	// picture's luma. Never enlarges: false for a size larger than the picture's, or an invalid view.
	bool reduce_luma(const image_view& image, int width, int height, std::vector<std::uint8_t>& plane);
}
