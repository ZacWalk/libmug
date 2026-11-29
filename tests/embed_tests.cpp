// This file is part of libmug.
// Copyright 2026  Zac Walker
// SPDX-License-Identifier: MIT

// Purpose: Tests for recognition: the crop sampled from every pixel format, and SFace's vector held to OpenCV's - the
// vector FaceRecognizerSF makes of the same face in the same picture - whatever the picture's orientation and
// whichever instruction set runs it. Built unless LIBMUG_RECOGNITION is off.

#include "libmug/embed.h"

#include "kernels.h"
#include "pictures.h"
#include "test.h"

#include <cmath>
#include <optional>
#include <string>

using namespace libmug;

namespace
{
	// The face in the wave picture: its five landmarks, upright.
	const landmarks wave_face{point{151.25, 121.5}, point{229.75, 117.25}, point{192.5, 161.75}, point{158.0, 201.5},
	                          point{223.5, 197.0}};

	constexpr double max_outside = 0.25;

	float similarity(const face_vector& a, const face_vector& b)
	{
		auto sum = 0.0;
		for (auto i = 0; i < vector_size; ++i) sum += static_cast<double>(a[i]) * b[i];
		return static_cast<float>(sum);
	}

	std::optional<face_vector> embed(face_embedder& embedder, const image_view& view)
	{
		// NOLINTNEXTLINE(clang-analyzer-cplusplus.Move): one test embeds with an embedder moved from, on purpose
		const auto v = embedder.embed(view, wave_face, max_outside);
		if (!v) return {};
		return *v;
	}

	std::optional<face_vector> embed(face_embedder& embedder, const pictures::picture& p)
	{
		return embed(embedder, p.view());
	}

	std::array<std::uint8_t, crop_bytes> crop_of(const pictures::picture& p)
	{
		std::array<std::uint8_t, crop_bytes> crop{};
		const auto fit = template_fit(wave_face);
		const auto view = p.view();
		if (fit)
			CHECK(sample_crop(view, fit->after(upright_map(view.width, view.height, view.orientation)), 1.0, crop));
		return crop;
	}
}

TEST("Should embed a face as OpenCV does")
{
	// OpenCV 5's FaceRecognizerSF, alignCrop then feature, of the wave picture's face, normalised.
	static constexpr face_vector opencv_vector{
		0.0222639f,  0.0116600f,  0.0637725f,  0.1163644f,  0.0312922f,  0.0258674f,  -0.0018979f, 0.0211776f,
		-0.0613259f, -0.0771938f, -0.0457332f, -0.0633169f, 0.0501194f,  -0.0804273f, -0.0112990f, -0.1857861f,
		0.0651837f,  -0.0068949f, 0.0005731f,  -0.1220819f, -0.1206406f, -0.1636340f, -0.0300920f, -0.0923347f,
		-0.0741595f, 0.1825008f,  0.0440244f,  0.1141187f,  0.0524145f,  0.0054019f,  0.1021151f,  -0.0722659f,
		0.1262347f,  0.0005352f,  0.0560417f,  -0.1173580f, -0.0309009f, 0.0531643f,  -0.1154659f, 0.0895660f,
		-0.1491146f, -0.0625991f, 0.2108628f,  -0.0509708f, -0.0626376f, 0.0426237f,  -0.1475838f, 0.0712570f,
		0.0506435f,  -0.2046028f, 0.0077556f,  0.0003730f,  0.1802631f,  -0.0228814f, -0.0599463f, 0.1205134f,
		0.0630331f,  0.0558201f,  0.0541655f,  -0.0778639f, 0.0362833f,  0.1274121f,  -0.0760770f, -0.0318679f,
		0.0303186f,  -0.0001573f, -0.0940433f, 0.0935559f,  -0.0419708f, 0.0410096f,  0.0105011f,  -0.0035213f,
		-0.0684520f, -0.0060905f, 0.0171568f,  0.0099492f,  0.0289446f,  -0.0515555f, -0.0143639f, -0.0297977f,
		0.0393805f,  -0.0676632f, -0.0011894f, 0.0679668f,  -0.1990432f, 0.0736169f,  0.0022371f,  0.1318178f,
		0.0688634f,  -0.1220075f, 0.0389319f,  0.0900838f,  0.1766631f,  0.1465437f,  0.1280898f,  0.0031053f,
		-0.1866699f, 0.0154567f,  0.0736824f,  0.0338481f,  0.1300844f,  0.0847311f,  0.1037105f,  -0.1106658f,
		-0.0047214f, -0.1789947f, 0.0202236f,  0.0747113f,  0.0200419f,  0.0067526f,  -0.0440868f, -0.0258618f,
		0.1284234f,  -0.1986071f, 0.0577463f,  0.0010972f,  0.0714420f,  0.0989925f,  -0.0769841f, 0.0350135f,
		0.0023991f,  0.0221654f,  -0.1439745f, 0.0959834f,  0.1080849f,  -0.0499579f, 0.1012038f,  -0.0939061f};

	face_embedder embedder;
	CHECK(embedder.ready());

	const auto embedded = embed(embedder, pictures::wave());
	CHECK(embedded.has_value());
	if (!embedded) return;

	// SFace's threshold holds for OpenCV's vectors, so libmug's must be OpenCV's to within the quantized weights'
	// rounding: over LFW's pairs the 8-bit and 4-bit weights agree with single precision to 0.998 at worst, and
	// decide the same pairs.
	const auto agreement = similarity(*embedded, opencv_vector);
	std::printf("  agreement with OpenCV %.6f\n", agreement);
	CHECK(agreement > 0.997f);
	CHECK_NEAR(similarity(*embedded, *embedded), 1.0, 1e-5);
}

TEST("Should embed a face alike whatever the picture's orientation")
{
	face_embedder embedder;
	const auto upright = pictures::wave();
	const auto expected = embed(embedder, upright);
	CHECK(expected.has_value());
	if (!expected) return;

	// A quarter turn or a mirror moves every pixel centre onto another, so the crop - and the vector - are the same.
	for (auto o = static_cast<int>(orientation::top_right); o <= static_cast<int>(orientation::left_bottom); ++o)
	{
		const auto turned = embed(embedder, pictures::stored_turned(upright, static_cast<orientation>(o)));
		CHECK(turned.has_value());
		if (turned) CHECK(similarity(*expected, *turned) > 0.99999f);
	}
}

TEST("Should embed alike under every instruction set")
{
	face_embedder embedder;
	const auto picture = pictures::wave();
	const auto expected = embed(embedder, picture);
	CHECK(expected.has_value());
	if (!expected) return;

	for (const auto target : detail::targets())
	{
		detail::use_target(target);
		const auto v = embed(embedder, picture);
		CHECK(v.has_value());
		if (v)
		{
			const auto s = similarity(*expected, *v);
			std::printf("  %s %.7f\n", detail::target_name(target), s);
			CHECK(s > 0.99999f);
		}
	}

	detail::use_target(0);
}

TEST("Should sample a crop alike from packed, NV12 and gray pictures")
{
	const auto packed = pictures::wave();
	const auto from_packed = crop_of(packed);

	// NV12 carries a quarter of the colour, so its crop differs where colour changes within two pixels; the wave
	// picture's colour does, everywhere, so the bar is the vector's rather than the pixels'.
	face_embedder embedder;
	const auto expected = embed(embedder, packed);
	const auto planar = embed(embedder, pictures::as_nv12(packed));
	CHECK(expected.has_value() && planar.has_value());
	if (expected && planar) CHECK(similarity(*expected, *planar) > 0.98f);

	// A gray picture's crop is its luma in all three colours: the packed grey copy's crop, to the byte.
	const auto from_gray = crop_of(pictures::as_gray(packed));
	const auto from_grey_packed = crop_of(pictures::as_gray(packed, true));
	CHECK(from_gray == from_grey_packed);

	auto differs = false;
	for (std::size_t i = 0; i < crop_bytes; ++i) differs = differs || from_packed[i] != from_gray[i];
	CHECK(differs);
}

TEST("Should refuse a face that lies past the picture")
{
	face_embedder embedder;
	const auto picture = pictures::wave();

	// The same face moved past the picture's left edge, most of its crop with it.
	auto outside = wave_face;
	for (auto& p : outside) p.x -= 250.0;

	CHECK(embedder.embed(picture.view(), outside, max_outside).error() == error::outside);
	CHECK(embedder.embed(picture.view(), outside, 1.0));

	// Black past the edge, as OpenCV's constant border is.
	std::array<std::uint8_t, crop_bytes> crop{};
	const auto fit = template_fit(outside);
	CHECK(fit.has_value());
	if (fit) CHECK(sample_crop(picture.view(), *fit, 1.0, crop));
	CHECK(crop[0] == 0 && crop[1] == 0 && crop[2] == 0);

	CHECK(embedder.embed(image_view{}, wave_face, max_outside).error() == error::invalid_view);

	const landmarks together{point{10.0, 10.0}, point{10.0, 10.0}, point{10.0, 10.0}, point{10.0, 10.0},
	                         point{10.0, 10.0}};
	CHECK(embedder.embed(picture.view(), together, max_outside).error() == error::degenerate);
	CHECK(sample_crop(picture.view(), affine{{1.0, 2.0, 0.0, 2.0, 4.0, 0.0}}, 1.0, crop).error() == error::degenerate);
}

TEST("Should embed bgra8 as bgrx8, and with an embedder moved from")
{
	face_embedder embedder;
	auto picture = pictures::wave();
	const auto expected = embed(embedder, picture);
	CHECK(expected.has_value());
	if (!expected) return;

	for (std::size_t i = 3; i < picture.pixels.size(); i += 4) picture.pixels[i] = static_cast<std::uint8_t>(i * 7);
	auto bgra = picture.view();
	bgra.format = pixel_format::bgra8;
	const auto from_bgra = embed(embedder, bgra);
	CHECK(from_bgra.has_value());
	if (from_bgra) CHECK(*from_bgra == *expected);

	face_embedder moved(std::move(embedder));
	const auto from_moved = embed(moved, picture);
	CHECK(from_moved.has_value() && *from_moved == *expected);
	const auto from_emptied = embed(embedder, picture); // NOLINT(bugprone-use-after-move)
	CHECK(from_emptied.has_value() && *from_emptied == *expected);
}
