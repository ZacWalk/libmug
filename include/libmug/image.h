// This file is part of libmug.
// Copyright 2026  Zac Walker
// SPDX-License-Identifier: MIT

// Purpose: The pictures libmug reads and the geometry it answers in - a view of pixels the caller owns, packed
// blue, green and red, NV12 or one plane of luma, with the orientation it is shown in; points, rectangles and affine
// maps; where a picture's stored pixels are shown; and the plane of luminance the detector reads.
//
// The view shares its member names and numbering with libfiles::image_view and libdesktop's core::surface_view, so
// conversion between them is member-wise only (never reinterpret_cast: orientation is uint8_t-backed here versus
// uint16_t in libfiles, and core::surface_view carries extra planar colour fields).
//
// Lifetime: a view borrows. libmug reads its pixels during a call and keeps nothing of them after it returns;
// nothing a call answers points into them.

#pragma once

#include "libmug/result.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace libmug
{
	// How a picture's stored pixels are turned to be shown, numbered as EXIF numbers it: top_left is upright, and
	// right_top - a phone's photograph held upright - stores the picture's right-hand side as its first row. A value
	// outside 1 to 8 - the 0 some applications keep for "none stated" - reads as top_left.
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

	// How a picture's pixels lie in memory. Numbered as libfiles numbers its pixel formats, so one converts to the
	// other with a cast; the numbers libmug does not read - libfiles' sixteen-bit formats, 3 and 4 - are left out.
	enum class pixel_format : std::uint8_t
	{
		// Four bytes a pixel: blue, green, red, then one that carries no colour.
		bgrx8 = 0,
		// 4:2:0 YCbCr, BT.601: an 8-bit luma plane, then a plane of half as many rows of interleaved Cb, Cr pairs,
		// one pair for each two by two luma samples.
		nv12 = 1,
		// Four bytes a pixel: blue, green, red and alpha. Read as bgrx8 is: the alpha is not looked at.
		bgra8 = 2,
		// One 8-bit plane of luma.
		gray8 = 5,
	};

	// Pixels the caller owns, read and never written: height rows of width pixels, stride bytes apart, as stored -
	// not turned by their orientation.
	//
	// Conversion between libmug::image_view, libfiles::image_view and libdesktop's core::surface_view is member-wise
	// only - never reinterpret_cast. The layouts differ: orientation is uint8_t-backed here versus uint16_t in
	// libfiles::image_view, and core::surface_view carries extra trailing planar colour fields.
	struct image_view
	{
		const std::uint8_t* pixels = nullptr;
		// Bytes from one row to the next: at least a row's pixels.
		std::ptrdiff_t stride = 0;
		int width = 0;
		int height = 0;
		pixel_format format = pixel_format::bgrx8;
		// nv12 and gray8: samples coded from 16 to 235, as video codes them, rather than from 0 to 255.
		bool limited_range = false;
		// How the stored pixels are shown.
		libmug::orientation orientation = libmug::orientation::top_left;
		// nv12: the chroma plane, its rows chroma_stride bytes apart. Null where it follows the luma plane, as one
		// block of NV12 holds it: at pixels + stride * height, its rows stride bytes apart.
		const std::uint8_t* chroma = nullptr;
		std::ptrdiff_t chroma_stride = 0;

		// Pixels to read: a known format, a size above zero, and the planes it needs.
		bool valid() const noexcept;

		// The same pixels from stored (x, y), part_width by part_height of them, clipped to the picture, with the
		// same orientation and the chroma plane named; for nv12, from even coordinates, which its chroma needs. Empty
		// where nothing is left.
		image_view part(int x, int y, int part_width, int part_height) const noexcept;
	};

	// The geometry libmug answers in. Each is laid out as the type an application most likely holds the same value
	// in - point and rect as libdesktop's pointd and rectd, x and y then width and height, in doubles, for a face's
	// sub-pixel box and landmarks; extent as its sizei, two ints - so either converts to the other by copying its
	// members in order, with no cast.
	struct point
	{
		double x = 0.0;
		double y = 0.0;

		friend bool operator==(const point&, const point&) = default;
	};

	struct rect
	{
		double x = 0.0;
		double y = 0.0;
		double width = 0.0;
		double height = 0.0;

		friend bool operator==(const rect&, const rect&) = default;
	};

	struct extent
	{
		int width = 0;
		int height = 0;

		friend bool operator==(const extent&, const extent&) = default;
	};

	// An affine map of points, as rows: x' = m[0] x + m[1] y + m[2], y' = m[3] x + m[4] y + m[5] - OpenCV's 2 by 3
	// matrix, as FaceRecognizerSF's alignment is written. A map that lists its six numbers column by column, as
	// libdesktop's affined does, takes them as m[0], m[3], m[1], m[4], m[2], m[5].
	struct affine
	{
		std::array<double, 6> m{1.0, 0.0, 0.0, 0.0, 1.0, 0.0};

		point apply(const point p) const noexcept
		{
			return {m[0] * p.x + m[1] * p.y + m[2], m[3] * p.x + m[4] * p.y + m[5]};
		}

		// This map after `first`: first, then this.
		affine after(const affine& first) const noexcept;
		// Degenerate for a map that collapses the plane.
		result<affine> invert() const noexcept;
	};

	// The size a picture of width by height stored pixels is shown at.
	extent upright_extent(int width, int height, orientation o) noexcept;

	// Where stored pixels are shown: the orientation as a map of pixel centres, from a picture width by height
	// pixels as stored to its upright pixels.
	affine upright_map(int width, int height, orientation o) noexcept;

	// One 8-bit plane, width by height as stored and rows packed, turned as it is shown, into `shown`, whose memory
	// a caller that turns many planes reuses. Fails with invalid_argument for a size of zero or a plane shorter than
	// its size says.
	result<void> orient_plane(std::span<const std::uint8_t> plane, int width, int height, orientation o,
	                          std::vector<std::uint8_t>& shown);

	// The picture's luminance, full range, reduced by averaging its area to width by height in its stored
	// orientation, as one plane of rows packed, into `plane`: BT.601's weights of a packed picture's colour, and an
	// NV12 or gray picture's luma. Never enlarges: fails with invalid_argument for a size of zero or larger than the
	// picture's, and invalid_view for a view that is not valid().
	result<void> reduce_luma(const image_view& image, int width, int height, std::vector<std::uint8_t>& plane);
}
