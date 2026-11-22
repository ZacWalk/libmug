// This file is part of libmug.
// Copyright 2026  Zac Walker
// SPDX-License-Identifier: MIT

// Purpose: The pictures the tests read - libfacedetection's sample photographs, decoded, and pictures made here -
// held as packed pixels, and the same pixels stored turned, as NV12 or as one plane of luma.

#pragma once

#include "libmug/image.h"

#include <cstdint>
#include <optional>
#include <string_view>
#include <vector>

namespace pictures
{
	struct picture
	{
		libmug::pixel_format format = libmug::pixel_format::bgrx8;
		int width = 0;
		int height = 0;
		libmug::orientation orientation = libmug::orientation::top_left;
		bool limited_range = false;
		std::vector<std::uint8_t> pixels;
		std::vector<std::uint8_t> chroma;

		libmug::image_view view() const;
	};

	// One of libfacedetection's sample photographs, packed.
	std::optional<picture> sample(std::string_view name);

	// A picture's luma, as the detector weighs it: BT.601's weights in 256ths, rounded.
	std::uint8_t luma(const std::uint8_t* bgrx);

	// The same upright picture stored as `o` stores it: shown through o, it is the original.
	picture stored_turned(const picture& upright, libmug::orientation o);

	// A packed picture as NV12, BT.601 at full range, each chroma sample the mean of its two by two pixels.
	picture as_nv12(const picture& packed);

	// A packed picture as one plane of its luma, each pixel's grey copied to all three colours when `packed`.
	picture as_gray(const picture& packed, bool packed_gray = false);

	// Three waves of whole numbers, 400 by 300, the picture OpenCV was asked for a face vector of, so that neither
	// side's decoder stands between them.
	picture wave();
}
