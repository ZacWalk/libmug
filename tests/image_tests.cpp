// This file is part of libmug.
// Copyright 2026  Zac Walker
// SPDX-License-Identifier: MIT

// Purpose: Tests for pictures and their geometry: the luminance the detector reads, from packed colour, NV12 and
// gray alike, reduced and normalised; a plane turned as it is shown, and the same turn as a map of points; and
// views of part of a picture.

#include "libmug/image.h"

#include "pictures.h"
#include "test.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <random>
#include <vector>

using namespace libmug;

namespace
{
	// width by height pixels of grey noise, packed and as one plane.
	std::pair<pictures::picture, pictures::picture> noise(const int width, const int height)
	{
		pictures::picture packed;
		packed.width = width;
		packed.height = height;
		packed.pixels.resize(static_cast<std::size_t>(width) * height * 4);
		auto seed = 0x9e3779b9u;

		for (std::size_t i = 0; i < static_cast<std::size_t>(width) * height; ++i)
		{
			seed = seed * 1664525u + 1013904223u;
			const auto value = static_cast<std::uint8_t>(seed >> 24);
			std::fill_n(packed.pixels.data() + i * 4, 3, value);
			packed.pixels[i * 4 + 3] = 255;
		}

		return {packed, pictures::as_gray(packed)};
	}
}

TEST("Should reduce luminance alike from packed and gray pictures, at odd extents")
{
	const auto [packed, gray] = noise(64, 32);

	// A grey pixel's luma is its value, so both reductions read one plane and must agree to the byte.
	for (const auto [width, height] : {extent{16, 8}, extent{15, 7}, extent{64, 32}, extent{31, 32}, extent{1, 1}})
	{
		std::vector<std::uint8_t> from_packed;
		std::vector<std::uint8_t> from_gray;
		CHECK(reduce_luma(packed.view(), width, height, from_packed));
		CHECK(reduce_luma(gray.view(), width, height, from_gray));
		CHECK_EQ(from_gray.size(), static_cast<std::size_t>(width) * height);
		CHECK(from_packed == from_gray);
	}

	// Averaging areas, down then across, each pass rounded: a two by two reduction of four samples is the rounded
	// mean of its columns' rounded means.
	std::vector<std::uint8_t> half;
	CHECK(reduce_luma(gray.view(), 32, 16, half));
	const auto* const g = gray.pixels.data();
	CHECK_EQ(static_cast<int>(half[0]), ((g[0] + g[64] + 1) / 2 + (g[1] + g[65] + 1) / 2 + 1) / 2);

	std::vector<std::uint8_t> refused;
	CHECK(reduce_luma(gray.view(), 65, 32, refused).error() == error::invalid_argument);
	CHECK(reduce_luma(gray.view(), 0, 32, refused).error() == error::invalid_argument);
	CHECK(reduce_luma(image_view{}, 1, 1, refused).error() == error::invalid_view);
}

TEST("Should read bgra8 as bgrx8, whatever its alpha")
{
	auto [packed, gray] = noise(24, 16);
	std::vector<std::uint8_t> from_bgrx;
	CHECK(reduce_luma(packed.view(), 12, 8, from_bgrx));

	auto seed = 7u;
	for (std::size_t i = 3; i < packed.pixels.size(); i += 4)
	{
		seed = seed * 1664525u + 1013904223u;
		packed.pixels[i] = static_cast<std::uint8_t>(seed >> 24);
	}

	auto view = packed.view();
	view.format = pixel_format::bgra8;
	CHECK(view.valid());
	std::vector<std::uint8_t> from_bgra;
	CHECK(reduce_luma(view, 12, 8, from_bgra));
	CHECK(from_bgra == from_bgrx);

	const auto part = view.part(5, 3, 4, 4);
	CHECK(part.pixels == packed.pixels.data() + 3 * 24 * 4 + 5 * 4);
}

TEST("Should find an NV12 chroma plane that follows the luma when none is named")
{
	// One block of NV12, as a decoder or a video surface holds it: the chroma rows straight after the luma rows, at
	// the luma's stride.
	const auto [packed, gray] = noise(10, 8);
	const auto nv12 = pictures::as_nv12(packed);
	std::vector<std::uint8_t> block(nv12.pixels);
	block.insert(block.end(), nv12.chroma.begin(), nv12.chroma.end());

	auto followed = nv12.view();
	followed.pixels = block.data();
	followed.chroma = nullptr;
	followed.chroma_stride = 0;
	CHECK(followed.valid());

	// Named or followed, the planes read alike.
	std::vector<std::uint8_t> named_luma;
	std::vector<std::uint8_t> followed_luma;
	CHECK(reduce_luma(nv12.view(), 5, 4, named_luma));
	CHECK(reduce_luma(followed, 5, 4, followed_luma));
	CHECK(named_luma == followed_luma);

	// A part names the plane it reads: the whole picture's follows its luma, the part's does not.
	const auto planar = followed.part(3, 3, 4, 4);
	CHECK(planar.valid());
	CHECK(planar.chroma == block.data() + 10 * 8 + 1 * 10 + 2);
	CHECK_EQ(planar.chroma_stride, static_cast<std::ptrdiff_t>(10));

	// A stride too short for the chroma rows leaves no room for a plane to follow.
	auto narrow = gray.view();
	narrow.format = pixel_format::nv12;
	narrow.width = 9;
	narrow.stride = 9;
	CHECK(!narrow.valid());
}

TEST("Should read limited range luma at full range")
{
	// A WebP decodes limited range and a JPEG full range: the detector must see one brightness for one picture,
	// whichever it came as.
	for (const auto value : {0, 128, 255})
	{
		pictures::picture packed;
		packed.width = 4;
		packed.height = 2;
		packed.pixels.assign(32, static_cast<std::uint8_t>(value));

		auto nv12 = pictures::as_nv12(packed);
		nv12.limited_range = true;
		std::ranges::fill(nv12.pixels, static_cast<std::uint8_t>(16 + (value * 219 + 127) / 255));
		std::ranges::fill(nv12.chroma, std::uint8_t{128});

		std::vector<std::uint8_t> from_packed;
		std::vector<std::uint8_t> from_limited;
		CHECK(reduce_luma(packed.view(), 2, 2, from_packed));
		CHECK(reduce_luma(nv12.view(), 2, 2, from_limited));
		CHECK_EQ(static_cast<int>(from_packed[0]), value);
		CHECK(from_packed == from_limited);
	}
}

TEST("Should turn a plane as each orientation shows it")
{
	// Stored as
	//   1 2 3
	//   4 5 6
	// and shown as each orientation's EXIF meaning says: right_top's stored first row is the picture's right-hand
	// side, so it is shown turned a quarter clockwise.
	const std::vector<std::uint8_t> stored{1, 2, 3, 4, 5, 6};

	struct expectation
	{
		orientation o;
		extent shown;
		std::vector<std::uint8_t> pixels;
	};

	const expectation expectations[]{
		{orientation::top_left, {3, 2}, {1, 2, 3, 4, 5, 6}},     {orientation::top_right, {3, 2}, {3, 2, 1, 6, 5, 4}},
		{orientation::bottom_right, {3, 2}, {6, 5, 4, 3, 2, 1}}, {orientation::bottom_left, {3, 2}, {4, 5, 6, 1, 2, 3}},
		{orientation::left_top, {2, 3}, {1, 4, 2, 5, 3, 6}},     {orientation::right_top, {2, 3}, {4, 1, 5, 2, 6, 3}},
		{orientation::right_bottom, {2, 3}, {6, 3, 5, 2, 4, 1}}, {orientation::left_bottom, {2, 3}, {3, 6, 2, 5, 1, 4}},
	};

	for (const auto& e : expectations)
	{
		std::vector<std::uint8_t> shown;
		CHECK(orient_plane(stored, 3, 2, e.o, shown));
		CHECK(upright_extent(3, 2, e.o) == e.shown);
		CHECK(shown == e.pixels);

		// The same turn as a map of pixel centres, which is how a face's landmarks reach the stored pixels.
		const auto map = upright_map(3, 2, e.o);
		auto agrees = true;
		for (auto y = 0; y < 2; ++y)
		{
			for (auto x = 0; x < 3; ++x)
			{
				const auto p = map.apply({static_cast<double>(x), static_cast<double>(y)});
				const auto at = static_cast<std::size_t>(std::lround(p.y)) * e.shown.width + std::lround(p.x);
				agrees = agrees && shown[at] == stored[static_cast<std::size_t>(y) * 3 + x];
			}
		}
		CHECK(agrees);
	}

	std::vector<std::uint8_t> refused;
	CHECK(orient_plane(std::span(stored).first(5), 3, 2, orientation::right_top, refused).error() ==
	      error::invalid_argument);
}

TEST("Should map, combine and invert affine maps")
{
	// A phone held upright: the stored picture's top-left pixel is shown top right.
	const auto turn = upright_map(300, 400, orientation::right_top);
	const auto corner = turn.apply({0.0, 0.0});
	CHECK_NEAR(corner.x, 399.0, 1e-12);
	CHECK_NEAR(corner.y, 0.0, 1e-12);

	const affine scale{{2.0, 0.0, 5.0, 0.0, 3.0, -1.0}};
	const auto both = scale.after(turn);
	const auto p = both.apply({10.0, 20.0});
	const auto q = scale.apply(turn.apply({10.0, 20.0}));
	CHECK_NEAR(p.x, q.x, 1e-12);
	CHECK_NEAR(p.y, q.y, 1e-12);

	const auto back = both.invert();
	CHECK(back.has_value());
	const auto r = back->apply(p);
	CHECK_NEAR(r.x, 10.0, 1e-9);
	CHECK_NEAR(r.y, 20.0, 1e-9);

	const affine flat{{1.0, 2.0, 0.0, 2.0, 4.0, 0.0}};
	CHECK(flat.invert().error() == error::degenerate);
}

TEST("Should view part of a picture, NV12 from even coordinates")
{
	const auto [packed, gray] = noise(10, 8);
	const auto nv12 = pictures::as_nv12(packed);

	const auto part = packed.view().part(3, 2, 4, 5);
	CHECK(part.valid());
	CHECK_EQ(part.width, 4);
	CHECK_EQ(part.height, 5);
	CHECK(part.pixels == packed.pixels.data() + 2 * 40 + 3 * 4);

	// Odd coordinates widen the part to the chroma pair that holds them.
	const auto planar = nv12.view().part(3, 3, 4, 4);
	CHECK(planar.valid());
	CHECK_EQ(planar.width, 5);
	CHECK_EQ(planar.height, 5);
	CHECK(planar.pixels == nv12.pixels.data() + 2 * 10 + 2);
	CHECK(planar.chroma == nv12.chroma.data() + 1 * 10 + 2);

	// Clipped to the picture, and empty past it.
	CHECK_EQ(gray.view().part(8, 6, 10, 10).width, 2);
	CHECK(!gray.view().part(10, 0, 4, 4).valid());
	CHECK(!gray.view().part(-6, 0, 4, 4).valid());

	// Extreme coordinates and dimensions must not overflow signed 32-bit arithmetic.
	const auto huge = gray.view().part(4, 3, std::numeric_limits<int>::max(), std::numeric_limits<int>::max());
	CHECK(huge.valid());
	CHECK_EQ(huge.width, 6);
	CHECK_EQ(huge.height, 5);

	const auto huge_nv12 = nv12.view().part(3, 3, std::numeric_limits<int>::max(), std::numeric_limits<int>::max());
	CHECK(huge_nv12.valid());
	CHECK_EQ(huge_nv12.width, 8);
	CHECK_EQ(huge_nv12.height, 6);

	CHECK(!gray.view().part(std::numeric_limits<int>::min(), 0, std::numeric_limits<int>::min(), 4).valid());

	image_view huge_width{};
	huge_width.pixels = gray.pixels.data();
	huge_width.width = std::numeric_limits<int>::max();
	huge_width.height = 2;
	huge_width.stride = 10;
	huge_width.format = pixel_format::nv12;
	CHECK(!huge_width.valid());
}
