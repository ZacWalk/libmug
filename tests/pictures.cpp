// This file is part of libmug.
// Copyright 2026  Zac Walker
// SPDX-License-Identifier: MIT

// Purpose: The tests' pictures - decoding the sample photographs with stb_image, and storing a picture turned, as
// NV12 and as luma.

#include "pictures.h"

#include "stb_image.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <string>

namespace pictures
{
	libmug::image_view picture::view() const
	{
		libmug::image_view v;
		v.format = format;
		v.width = width;
		v.height = height;
		v.pixels = pixels.data();
		v.stride = format == libmug::pixel_format::bgrx8 ? static_cast<std::ptrdiff_t>(width) * 4 : width;
		v.chroma = chroma.empty() ? nullptr : chroma.data();
		v.chroma_stride = ((width + 1) / 2) * 2;
		v.limited_range = limited_range;
		v.orientation = orientation;
		return v;
	}

	std::optional<picture> sample(const std::string_view name)
	{
		const auto path = std::string(LIBMUG_FACE_SAMPLES) + "/" + std::string(name);
		int width = 0;
		int height = 0;
		int channels = 0;
		auto* const rgb = stbi_load(path.c_str(), &width, &height, &channels, 3);
		if (!rgb) return {};

		picture p;
		p.width = width;
		p.height = height;
		p.pixels.resize(static_cast<std::size_t>(width) * height * 4);
		for (std::size_t i = 0; i < static_cast<std::size_t>(width) * height; ++i)
		{
			p.pixels[i * 4] = rgb[i * 3 + 2];
			p.pixels[i * 4 + 1] = rgb[i * 3 + 1];
			p.pixels[i * 4 + 2] = rgb[i * 3];
			p.pixels[i * 4 + 3] = 255;
		}

		stbi_image_free(rgb);
		return p;
	}

	std::uint8_t luma(const std::uint8_t* bgrx)
	{
		return static_cast<std::uint8_t>((bgrx[0] * 29 + bgrx[1] * 150 + bgrx[2] * 77 + 128) >> 8);
	}

	picture stored_turned(const picture& upright, const libmug::orientation o)
	{
		const auto stored = libmug::swaps_axes(o) ? libmug::extent{upright.height, upright.width}
		                                          : libmug::extent{upright.width, upright.height};
		const auto shown = libmug::upright_map(stored.width, stored.height, o);

		picture p;
		p.width = stored.width;
		p.height = stored.height;
		p.orientation = o;
		p.pixels.resize(upright.pixels.size());

		for (auto y = 0; y < stored.height; ++y)
		{
			for (auto x = 0; x < stored.width; ++x)
			{
				const auto at = shown.apply({static_cast<double>(x), static_cast<double>(y)});
				const auto ux = static_cast<int>(std::lround(at.x));
				const auto uy = static_cast<int>(std::lround(at.y));
				std::copy_n(upright.pixels.data() + (static_cast<std::size_t>(uy) * upright.width + ux) * 4, 4,
				            p.pixels.data() + (static_cast<std::size_t>(y) * stored.width + x) * 4);
			}
		}

		return p;
	}

	picture as_nv12(const picture& packed)
	{
		picture p;
		p.format = libmug::pixel_format::nv12;
		p.width = packed.width;
		p.height = packed.height;
		p.orientation = packed.orientation;
		const auto chroma_width = (packed.width + 1) / 2;
		const auto chroma_height = (packed.height + 1) / 2;
		p.pixels.resize(static_cast<std::size_t>(packed.width) * packed.height);
		p.chroma.resize(static_cast<std::size_t>(chroma_width) * chroma_height * 2);

		const auto at = [&packed](const int x, const int y)
		{
			return packed.pixels.data() + (static_cast<std::size_t>(y) * packed.width + x) * 4;
		};

		for (auto y = 0; y < packed.height; ++y)
		{
			for (auto x = 0; x < packed.width; ++x)
			{
				const auto* const q = at(x, y);
				const auto v = 0.299 * q[2] + 0.587 * q[1] + 0.114 * q[0];
				p.pixels[static_cast<std::size_t>(y) * packed.width + x] = static_cast<std::uint8_t>(
					std::clamp(std::lround(v), 0L, 255L));
			}
		}

		for (auto cy = 0; cy < chroma_height; ++cy)
		{
			for (auto cx = 0; cx < chroma_width; ++cx)
			{
				auto cb = 0.0;
				auto cr = 0.0;
				auto n = 0;
				for (auto y = cy * 2; y < std::min(cy * 2 + 2, packed.height); ++y)
				{
					for (auto x = cx * 2; x < std::min(cx * 2 + 2, packed.width); ++x)
					{
						const auto* const q = at(x, y);
						cb += -0.168736 * q[2] - 0.331264 * q[1] + 0.5 * q[0];
						cr += 0.5 * q[2] - 0.418688 * q[1] - 0.081312 * q[0];
						++n;
					}
				}

				auto* const pair = p.chroma.data() + (static_cast<std::size_t>(cy) * chroma_width + cx) * 2;
				pair[0] = static_cast<std::uint8_t>(std::clamp(std::lround(128.0 + cb / n), 0L, 255L));
				pair[1] = static_cast<std::uint8_t>(std::clamp(std::lround(128.0 + cr / n), 0L, 255L));
			}
		}

		return p;
	}

	picture as_gray(const picture& packed, const bool packed_gray)
	{
		picture p;
		p.format = packed_gray ? libmug::pixel_format::bgrx8 : libmug::pixel_format::gray8;
		p.width = packed.width;
		p.height = packed.height;
		p.orientation = packed.orientation;
		const auto count = static_cast<std::size_t>(packed.width) * packed.height;
		p.pixels.resize(packed_gray ? count * 4 : count);

		for (std::size_t i = 0; i < count; ++i)
		{
			const auto v = luma(packed.pixels.data() + i * 4);
			if (packed_gray)
			{
				std::fill_n(p.pixels.data() + i * 4, 3, v);
				p.pixels[i * 4 + 3] = 255;
			}
			else
			{
				p.pixels[i] = v;
			}
		}

		return p;
	}

	picture wave()
	{
		const auto value = [](const int t)
		{
			return static_cast<std::uint8_t>(std::abs(t % 510 - 255));
		};

		picture p;
		p.width = 400;
		p.height = 300;
		p.pixels.resize(static_cast<std::size_t>(p.width) * p.height * 4);

		for (auto y = 0; y < p.height; ++y)
		{
			for (auto x = 0; x < p.width; ++x)
			{
				auto* const q = p.pixels.data() + (static_cast<std::size_t>(y) * p.width + x) * 4;
				q[0] = value(x * 5 + y * 3);
				q[1] = value(x * 2 + y * 7);
				q[2] = value(x * 3 + y + 100);
				q[3] = 255;
			}
		}

		return p;
	}
}
