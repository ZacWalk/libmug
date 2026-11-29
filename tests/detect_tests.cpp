// This file is part of libmug.
// Copyright 2026  Zac Walker
// SPDX-License-Identifier: MIT

// Purpose: Tests for detection: libmug's YuNet held to libfacedetection's own detector over the same weights -
// exactly where both read the same grey picture, and closely where libfacedetection reads colour - then
// libfacedetection's sample photographs, in every orientation, as NV12, reduced, the stable order, and the template
// fit.

#include "libmug/detect.h"

#include "pictures.h"
#include "test.h"

#include <facedetect_hw.h>
#include <hw_blob.h>
#include <hw_image.h>
#include <hw_model.h>
#include <hw_network.h>
#include <hw_postprocess.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <vector>

using namespace libmug;

namespace
{
	double box_overlap(const rect& a, const rect& b)
	{
		const auto width = std::min(a.x + a.width, b.x + b.width) - std::max(a.x, b.x);
		const auto height = std::min(a.y + a.height, b.y + b.height) - std::max(a.y, b.y);
		if (width <= 0.0 || height <= 0.0) return 0.0;
		const auto intersection = width * height;
		return intersection / (a.width * a.height + b.width * b.height - intersection);
	}

	bool contains(const rect& r, const point p)
	{
		return p.x >= r.x && p.y >= r.y && p.x <= r.x + r.width && p.y <= r.y + r.height;
	}

	void check_same_faces(const face_set& expected, const face_set& actual, const double tolerance)
	{
		CHECK(expected.shown == actual.shown);
		CHECK_EQ(actual.faces.size(), expected.faces.size());

		for (std::size_t i = 0; i < std::min(expected.faces.size(), actual.faces.size()); ++i)
		{
			const auto& e = expected.faces[i];
			const auto& a = actual.faces[i];
			CHECK_NEAR(a.bounds.x, e.bounds.x, tolerance);
			CHECK_NEAR(a.bounds.y, e.bounds.y, tolerance);
			CHECK_NEAR(a.bounds.width, e.bounds.width, tolerance);
			CHECK_NEAR(a.bounds.height, e.bounds.height, tolerance);

			for (auto m = 0; m < landmark_count; ++m)
			{
				CHECK_NEAR(a.marks[m].x, e.marks[m].x, tolerance);
				CHECK_NEAR(a.marks[m].y, e.marks[m].y, tolerance);
			}
		}
	}

	std::vector<std::uint8_t> bgr_of(const pictures::picture& p)
	{
		std::vector<std::uint8_t> bgr(static_cast<std::size_t>(p.width) * p.height * 3);
		for (std::size_t i = 0; i < static_cast<std::size_t>(p.width) * p.height; ++i)
			std::copy_n(p.pixels.data() + i * 4, 3, bgr.data() + i * 3);
		return bgr;
	}

	// Never reduced: the network reads the picture's own pixels.
	detect_options whole(const int confidence = 70)
	{
		detect_options options;
		options.confidence = confidence;
		options.edge = 0;
		return options;
	}
}

// Where libfacedetection reads a grey picture, each pixel's luma in all three colours, libmug reads the luma: its
// first layer's three weights a tap summed into one, its heads merged. What it finds must be what libfacedetection
// finds, to the whole pixels libfacedetection truncates to.
TEST("Should find what libfacedetection finds in a grey picture")
{
	static const auto model = fdt::hw::LoadStaticModel();
	face_detector detector;

	for (const auto* const name : {"test.jpg", "test2.jpg"})
	{
		const auto picture = pictures::sample(name);
		CHECK(picture.has_value());
		if (!picture) continue;

		const auto grey = pictures::as_gray(*picture, true);
		const auto bgr = bgr_of(grey);
		fdt::hw::HwBlob input;
		fdt::hw::HwNetworkWorkspace workspace;
		fdt::hw::HwHeadOutputs heads;
		fdt::hw::HwDecodedOutputs decoded;
		fdt::hw::ImageToInitialBlobHwTo(bgr.data(), grey.width, grey.height, 3, grey.width * 3, &input);
		fdt::hw::ForwardNetworkHwTo(input, model, &workspace, &heads);
		fdt::hw::DecodeAndConcatHwTo(&heads, &decoded);
		const auto references = fdt::hw::DetectionOutputHw(decoded, 0.45f, 0.5f, 1000, 512);

		// libfacedetection reports a face of any size.
		auto options = whole(50);
		options.min_face_edge = 0.0;
		const auto found = *detector.detect(pictures::as_gray(*picture).view(), options);
		CHECK(!references.empty());
		CHECK_EQ(found.faces.size(), references.size());

		for (const auto& r : references)
		{
			const auto match = std::ranges::find_if(found.faces, [&r](const face& f)
			{ return std::abs(f.bounds.x - r.x) < 1.01 && std::abs(f.bounds.y - r.y) < 1.01; });
			CHECK(match != found.faces.end());
			if (match == found.faces.end()) continue;

			CHECK_NEAR(match->bounds.width, r.w, 1.01);
			CHECK_NEAR(match->bounds.height, r.h, 1.01);
			CHECK_NEAR(match->confidence, static_cast<int>(r.score * 100.0f), 1.0);
			for (auto m = 0; m < landmark_count; ++m)
			{
				CHECK_NEAR(match->marks[m].x, r.lm[m * 2], 1.01);
				CHECK_NEAR(match->marks[m].y, r.lm[m * 2 + 1], 1.01);
			}
		}
	}
}

// libfacedetection's own entry point reads colour. Luma may not change what is found: every face it is sure of,
// libmug finds, in the same place, and nothing else.
TEST("Should find from luma the faces libfacedetection finds in colour")
{
	face_detector detector;

	for (const auto* const name : {"test.jpg", "test2.jpg"})
	{
		const auto picture = pictures::sample(name);
		CHECK(picture.has_value());
		if (!picture) continue;

		auto bgr = bgr_of(*picture);
		std::vector<unsigned char> buffer(FACEDETECTION_HW_RESULT_BUFFER_SIZE);
		const auto* const result = facedetect_hw_cnn(buffer.data(), bgr.data(), picture->width, picture->height,
		                                             picture->width * 3);
		CHECK(result != nullptr);
		if (!result) continue;

		struct reference
		{
			int confidence;
			rect bounds;
		};

		std::vector<reference> references;
		for (auto i = 0; i < result[0]; ++i)
		{
			const auto* const r = std::bit_cast<const short*>(buffer.data() + 4) +
			                      FACEDETECTION_HW_RESULT_STRIDE_SHORTS * i;
			references.push_back({r[0], rect{static_cast<double>(r[1]), static_cast<double>(r[2]),
			                                 static_cast<double>(r[3]), static_cast<double>(r[4])}});
		}

		const auto found = *detector.detect(picture->view());
		const auto matching = [](const rect& box, const auto& candidates)
		{
			return std::ranges::find_if(candidates,
			                            [&box](const auto& c) { return box_overlap(box, c.bounds) >= 0.75; });
		};

		for (const auto& r : references)
		{
			if (r.confidence < 80) continue;
			const auto match = matching(r.bounds, found.faces);
			CHECK(match != found.faces.end());
			if (match != found.faces.end()) CHECK_NEAR(match->confidence, r.confidence, 5.0);
		}

		for (const auto& f : found.faces) CHECK(matching(f.bounds, references) != references.end());
	}
}

TEST("Should find the face in a portrait")
{
	const auto portrait = pictures::sample("test.jpg");
	CHECK(portrait.has_value());
	if (!portrait) return;

	face_detector detector;
	const auto found = *detector.detect(portrait->view());
	CHECK(found.shown == (extent{240, 320}));
	CHECK_EQ(found.faces.size(), std::size_t{1});
	if (found.faces.size() != 1) return;

	const auto& f = found.faces.front();
	CHECK(f.confidence >= 85);

	// The landmarks are a face's, in the detector's order: the eyes either side of the nose and above it, the nose
	// above the mouth.
	const auto& [left_eye, right_eye, nose, left_mouth, right_mouth] = f.marks;
	CHECK(left_eye.x < nose.x && nose.x < right_eye.x);
	CHECK(std::max(left_eye.y, right_eye.y) < nose.y);
	CHECK(nose.y < std::min(left_mouth.y, right_mouth.y));
	CHECK(left_mouth.x < right_mouth.x);
	CHECK(std::ranges::all_of(f.marks, [&f](const point p) { return contains(f.bounds, p); }));

	// Both floors decide what is reported.
	detect_options sure;
	sure.confidence = f.confidence + 1;
	CHECK(detector.detect(portrait->view(), sure)->faces.empty());

	detect_options large;
	large.min_face_edge = f.bounds.width / found.shown.width + 0.05;
	CHECK(detector.detect(portrait->view(), large)->faces.empty());
}

TEST("Should find every face in a group photograph, once each, in order")
{
	const auto group = pictures::sample("test2.jpg");
	CHECK(group.has_value());
	if (!group) return;

	face_detector detector;
	const auto found = *detector.detect(group->view());

	// Eleven faces, each found with confidence near 90. The next candidate scores near 30, so neither side of the
	// floor is close.
	CHECK_EQ(found.faces.size(), std::size_t{11});

	for (std::size_t i = 0; i < found.faces.size(); ++i)
	{
		const auto& f = found.faces[i];
		CHECK(f.confidence >= 80);
		CHECK(f.bounds.x >= 0.0 && f.bounds.y >= 0.0 && f.bounds.x + f.bounds.width <= found.shown.width &&
		      f.bounds.y + f.bounds.height <= found.shown.height);

		for (auto j = i + 1; j < found.faces.size(); ++j) CHECK(box_overlap(f.bounds, found.faces[j].bounds) < 0.2);
		if (i > 0) CHECK(std::lround(found.faces[i - 1].bounds.x) <= std::lround(f.bounds.x));
	}
}

// Most formats decode in the file's own orientation, so a portrait photograph reaches the detector on its side.
// The faces it reports are those of the picture as it is shown, whichever way it was stored.
TEST("Should find faces alike whatever the picture's orientation")
{
	const auto upright = pictures::sample("test.jpg");
	CHECK(upright.has_value());
	if (!upright) return;

	face_detector detector;
	const auto expected = *detector.detect(upright->view());
	CHECK_EQ(expected.faces.size(), std::size_t{1});

	for (auto o = static_cast<int>(orientation::top_right); o <= static_cast<int>(orientation::left_bottom); ++o)
	{
		const auto stored = pictures::stored_turned(*upright, static_cast<orientation>(o));
		CHECK_EQ(stored.width == upright->height, swaps_axes(stored.orientation));

		// Nothing is resampled at this size, so the network reads the same plane and answers the same.
		check_same_faces(expected, *detector.detect(stored.view()), 1e-6);
	}
}

TEST("Should find faces alike in NV12, gray and packed pictures")
{
	const auto group = pictures::sample("test2.jpg");
	CHECK(group.has_value());
	if (!group) return;

	face_detector detector;
	const auto from_packed = *detector.detect(group->view());

	// A gray picture of the packed one's luma is the same plane; NV12's luma differs from it by rounding.
	check_same_faces(from_packed, *detector.detect(pictures::as_gray(*group).view()), 1e-9);
	check_same_faces(from_packed, *detector.detect(pictures::as_nv12(*group).view()), 0.5);
}

TEST("Should find faces in a picture larger than the detector reads")
{
	const auto group = pictures::sample("test2.jpg");
	CHECK(group.has_value());
	if (!group) return;

	face_detector detector;
	const auto full = *detector.detect(group->view(), whole());

	// The detector reads a plane whose long edge is 320 here, so every box it finds is scaled back to the
	// picture's own size.
	detect_options bounded;
	bounded.edge = 320;
	const auto reduced = *detector.detect(group->view(), bounded);
	CHECK(reduced.shown == full.shown);
	CHECK_EQ(reduced.faces.size(), full.faces.size());

	// On a plane little more than half the picture's width a face is some twenty pixels across, and its box moves
	// by a pixel or two of them.
	for (const auto& f : reduced.faces)
	{
		CHECK(std::ranges::any_of(full.faces, [&f](const face& g) { return box_overlap(f.bounds, g.bounds) >= 0.6; }));
	}

	// Reduced while still on its side and turned after, a stored quarter turn reads as nearly the same plane as
	// the upright picture.
	const auto stored = pictures::stored_turned(*group, orientation::right_top);
	check_same_faces(reduced, *detector.detect(stored.view(), bounded), 1.5);
}

TEST("Should find no face where there is none")
{
	pictures::picture gradient;
	gradient.width = 320;
	gradient.height = 240;
	gradient.pixels.resize(320 * 240 * 4);
	for (auto y = 0; y < 240; ++y)
	{
		for (auto x = 0; x < 320; ++x)
		{
			auto* const p = gradient.pixels.data() + (static_cast<std::size_t>(y) * 320 + x) * 4;
			p[0] = static_cast<std::uint8_t>(x * 255 / 319);
			p[1] = static_cast<std::uint8_t>(y * 255 / 239);
			p[2] = static_cast<std::uint8_t>((x + y) * 255 / 558);
			p[3] = 255;
		}
	}

	face_detector detector;
	CHECK(detector.detect(gradient.view())->faces.empty());

	// A view with no picture in it is not a picture without faces: the detector says which it was given.
	const auto nothing = detector.detect(image_view{});
	CHECK(nothing.error() == error::invalid_view);
	CHECK(nothing->faces.empty());
	CHECK(nothing->shown == (extent{0, 0}));
}

TEST("Should find faces alike in bgra8, in one NV12 block, and with a detector moved from")
{
	const auto group = pictures::sample("test2.jpg");
	CHECK(group.has_value());
	if (!group) return;

	face_detector detector;
	const auto from_packed = *detector.detect(group->view());

	// bgra8 is read as bgrx8 is, whatever its alpha.
	auto with_alpha = *group;
	for (std::size_t i = 3; i < with_alpha.pixels.size(); i += 4) with_alpha.pixels[i] = static_cast<std::uint8_t>(i);
	auto bgra = with_alpha.view();
	bgra.format = pixel_format::bgra8;
	check_same_faces(from_packed, *detector.detect(bgra), 1e-9);

	// The chroma plane named, or following the luma as one block holds it, reads alike.
	const auto nv12 = pictures::as_nv12(*group);
	const auto stride = (static_cast<std::size_t>(nv12.width) + 1) / 2 * 2;
	std::vector<std::uint8_t> block(stride * static_cast<std::size_t>(nv12.height + (nv12.height + 1) / 2));
	for (auto y = 0; y < nv12.height; ++y)
		std::copy_n(nv12.pixels.data() + static_cast<std::size_t>(y) * nv12.width, nv12.width,
		            block.data() + static_cast<std::size_t>(y) * stride);
	std::ranges::copy(nv12.chroma, block.begin() + static_cast<std::ptrdiff_t>(stride) * nv12.height);
	auto followed = nv12.view();
	followed.pixels = block.data();
	followed.stride = static_cast<std::ptrdiff_t>(stride);
	followed.chroma = nullptr;
	followed.chroma_stride = 0;
	check_same_faces(*detector.detect(nv12.view()), *detector.detect(followed), 1e-12);

	// A detector moved from is as one newly made.
	face_detector moved(std::move(detector));
	check_same_faces(from_packed, *moved.detect(group->view()), 1e-9);
	// NOLINTNEXTLINE(bugprone-use-after-move,clang-analyzer-cplusplus.Move): used after the move on purpose
	check_same_faces(from_packed, *detector.detect(group->view()), 1e-9);
}

TEST("Should order faces stably, whatever order they arrive in")
{
	const auto at = [](const double x, const double y, const double size)
	{
		face f;
		f.bounds = {x, y, size, size};
		return f;
	};

	std::vector<face> detected{at(400, 100, 80), at(100, 300, 60), at(100, 100, 50), at(100.2, 100, 90)};

	auto ordered = detected;
	order_faces(ordered);

	// Left to right, then top to bottom, in whole pixels, then the larger of two boxes in one place first.
	CHECK_NEAR(ordered[0].bounds.width, 90.0, 1e-9);
	CHECK_NEAR(ordered[1].bounds.width, 50.0, 1e-9);
	CHECK_NEAR(ordered[2].bounds.y, 300.0, 1e-9);
	CHECK_NEAR(ordered[3].bounds.x, 400.0, 1e-9);

	std::ranges::reverse(detected);
	order_faces(detected);
	for (std::size_t i = 0; i < ordered.size(); ++i)
	{
		CHECK_NEAR(detected[i].bounds.x, ordered[i].bounds.x, 1e-9);
		CHECK_NEAR(detected[i].bounds.width, ordered[i].bounds.width, 1e-9);
	}
}

TEST("Should fit landmarks onto SFace's template")
{
	// A face at twice the template's size, turned a little and moved: the fit undoes exactly that.
	const landmarks reference{point{38.2946, 51.6963}, point{73.5318, 51.5014}, point{56.0252, 71.7366},
	                          point{41.5493, 92.3655}, point{70.7299, 92.2041}};
	const auto angle = 0.3;
	const affine placed{
		{2.0 * std::cos(angle), -2.0 * std::sin(angle), 100.0, 2.0 * std::sin(angle), 2.0 * std::cos(angle), 50.0}};

	landmarks marks{};
	for (auto i = 0; i < landmark_count; ++i) marks[i] = placed.apply(reference[i]);

	const auto fit = template_fit(marks);
	CHECK(fit.has_value());
	if (!fit) return;

	for (auto i = 0; i < landmark_count; ++i)
	{
		// OpenCV's rounded mean of the template stands for the true one, a few millionths away.
		const auto p = fit->apply(marks[i]);
		CHECK_NEAR(p.x, reference[i].x, 1e-4);
		CHECK_NEAR(p.y, reference[i].y, 1e-4);
	}

	const landmarks together{point{10.0, 10.0}, point{10.0, 10.0}, point{10.0, 10.0}, point{10.0, 10.0},
	                         point{10.0, 10.0}};
	CHECK(template_fit(together).error() == error::degenerate);
}
