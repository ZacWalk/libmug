// This file is part of libmug.
// Copyright 2026  Zac Walker
// SPDX-License-Identifier: MIT

// Purpose: Tests for the kernels: each against a plain loop, under every instruction set the build dispatches to
// that this processor runs, at sizes that leave partial tiles and padded edges.

#include "kernels.h"
#include "test.h"

#include <algorithm>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

using namespace libmug::detail;

namespace
{
	std::vector<float> random_floats(const std::size_t n, std::mt19937& random, const float spread = 1.0f)
	{
		std::uniform_real_distribution<float> values(-spread, spread);
		std::vector<float> v(n);
		for (auto& f : v) f = values(random);
		return v;
	}

	float activated(const float v, const activation act, const float slope)
	{
		if (act == activation::relu) return std::max(v, 0.0f);
		if (act == activation::prelu) return v < 0.0f ? v * slope : v;
		return v;
	}

	// Runs body once under each instruction set, then returns to the best.
	template <typename Body> void each_target(Body body)
	{
		const auto all = targets();
		CHECK(!all.empty());

		for (const auto target : all)
		{
			use_target(target);
			body(std::string(target_name(target)));
		}

		use_target(0);
	}

	// The largest difference between two arrays, relative to the larger of 1 and the value.
	double worst(const std::vector<float>& expected, const float* actual)
	{
		auto result = 0.0;
		for (std::size_t i = 0; i < expected.size(); ++i)
		{
			const auto scale = std::max(1.0, std::abs(static_cast<double>(expected[i])));
			result = std::max(result, std::abs(static_cast<double>(expected[i]) - actual[i]) / scale);
		}
		return result;
	}
}

TEST("Should compute a pointwise layer as a plain product does")
{
	std::mt19937 random(1);

	// Pixel counts on either side of each tile's rows, and inputs that are no multiple of a vector.
	for (const std::size_t pixels : {1u, 5u, 6u, 13u, 40u})
	{
		for (const auto act : {activation::none, activation::relu, activation::prelu})
		{
			constexpr std::size_t k = 37;
			constexpr std::size_t panels = 2;
			constexpr std::size_t outputs = panels * panel_width;
			constexpr std::size_t in_stride = 40;
			constexpr std::size_t out_stride = 48;
			const auto in = random_floats(pixels * in_stride, random);
			const auto weights = random_floats(panels * k * panel_width, random);
			const auto bias = random_floats(outputs, random);
			const auto slopes = random_floats(outputs, random, 0.5f);

			std::vector<float> expected(pixels * outputs);
			for (std::size_t p = 0; p < pixels; ++p)
			{
				for (std::size_t o = 0; o < outputs; ++o)
				{
					auto sum = static_cast<double>(bias[o]);
					const auto* const panel = weights.data() + (o / panel_width) * k * panel_width + o % panel_width;
					for (std::size_t i = 0; i < k; ++i)
						sum += static_cast<double>(in[p * in_stride + i]) * panel[i * panel_width];
					expected[p * outputs + o] = activated(static_cast<float>(sum), act, slopes[o]);
				}
			}

			each_target([&](const std::string&)
			{
				std::vector<float> out(pixels * out_stride, -99.0f);
				pointwise(in.data(), in_stride, pixels, k, weights.data(), panels, bias.data(), act,
				          act == activation::prelu ? slopes.data() : nullptr, out.data(), out_stride);

				std::vector<float> packed(pixels * outputs);
				for (std::size_t p = 0; p < pixels; ++p)
					std::copy_n(out.data() + p * out_stride, outputs, packed.data() + p * outputs);
				CHECK(worst(expected, packed.data()) < 1e-5);

				// The stride's gap is left as it was.
				auto untouched = true;
				for (std::size_t p = 0; p < pixels; ++p)
					untouched = untouched && out[p * out_stride + outputs] == -99.0f;
				CHECK(untouched);
			});
		}
	}
}

TEST("Should compute a depthwise layer as a plain loop does, padded by one")
{
	std::mt19937 random(2);

	for (const auto stride : {1, 2})
	{
		for (const auto& [height, width] : {std::pair{1, 1}, std::pair{2, 3}, std::pair{7, 9}, std::pair{8, 8}})
		{
			constexpr std::size_t channels = 32;
			const auto out_height = (height - 1) / stride + 1;
			const auto out_width = (width - 1) / stride + 1;
			const auto in = random_floats(static_cast<std::size_t>(height) * width * channels, random);
			const auto weights = random_floats(9 * channels, random);
			const auto bias = random_floats(channels, random);
			const auto slopes = random_floats(channels, random, 0.5f);

			std::vector<float> expected(static_cast<std::size_t>(out_height) * out_width * channels);
			for (auto oy = 0; oy < out_height; ++oy)
			{
				for (auto ox = 0; ox < out_width; ++ox)
				{
					for (std::size_t c = 0; c < channels; ++c)
					{
						auto sum = static_cast<double>(bias[c]);
						for (auto ky = 0; ky < 3; ++ky)
						{
							for (auto kx = 0; kx < 3; ++kx)
							{
								const auto y = oy * stride + ky - 1;
								const auto x = ox * stride + kx - 1;
								if (y < 0 || x < 0 || y >= height || x >= width) continue;
								sum += static_cast<double>(
										   in[(static_cast<std::size_t>(y) * width + x) * channels + c]) *
								       weights[static_cast<std::size_t>(ky * 3 + kx) * channels + c];
							}
						}
						expected[(static_cast<std::size_t>(oy) * out_width + ox) * channels + c] =
							activated(static_cast<float>(sum), activation::prelu, slopes[c]);
					}
				}
			}

			each_target([&](const std::string&)
			{
				std::vector<float> out(expected.size());
				depthwise(in.data(), height, width, channels, stride, weights.data(), bias.data(), activation::prelu,
				          slopes.data(), out.data(), out_height, out_width);
				CHECK(worst(expected, out.data()) < 1e-5);
			});
		}
	}
}

TEST("Should pool, upsample and add as plain loops do")
{
	std::mt19937 random(3);
	constexpr std::size_t channels = 16;

	// An odd edge's last row and column are in no window, as libfacedetection's pool leaves them.
	for (const auto& [height, width] : {std::pair{8, 6}, std::pair{7, 5}})
	{
		const auto out_height = height / 2;
		const auto out_width = width / 2;
		const auto in = random_floats(static_cast<std::size_t>(height) * width * channels, random);
		std::vector<float> expected(static_cast<std::size_t>(out_height) * out_width * channels);

		for (auto oy = 0; oy < out_height; ++oy)
		{
			for (auto ox = 0; ox < out_width; ++ox)
			{
				for (std::size_t c = 0; c < channels; ++c)
				{
					auto m = -1e30f;
					for (auto y = oy * 2; y < oy * 2 + 2; ++y)
					{
						for (auto x = ox * 2; x < ox * 2 + 2; ++x)
							m = std::max(m, in[(static_cast<std::size_t>(y) * width + x) * channels + c]);
					}
					expected[(static_cast<std::size_t>(oy) * out_width + ox) * channels + c] = m;
				}
			}
		}

		each_target([&](const std::string&)
		{
			std::vector<float> out(expected.size());
			max_pool(in.data(), height, width, channels, out.data(), out_height, out_width);
			CHECK(out == expected);
		});
	}

	const auto small = random_floats(3 * 4 * channels, random);
	const auto large = random_floats(6 * 8 * channels, random);
	std::vector<float> expected(large.size());
	for (auto y = 0; y < 6; ++y)
	{
		for (auto x = 0; x < 8; ++x)
		{
			for (std::size_t c = 0; c < channels; ++c)
			{
				const auto at = (static_cast<std::size_t>(y) * 8 + x) * channels + c;
				expected[at] = small[(static_cast<std::size_t>(y / 2) * 4 + x / 2) * channels + c] + large[at];
			}
		}
	}

	each_target([&](const std::string&)
	{
		// In place, as the detector's pyramid adds each level to the one below.
		auto out = large;
		upsample_add(small.data(), 4, out.data(), 6, 8, channels, out.data());
		CHECK(out == expected);
	});
}

TEST("Should compute a 4-bit fully connected layer as its integers and steps say")
{
	std::mt19937 random(4);
	constexpr std::size_t k = 192;
	constexpr std::size_t outputs = 5;
	constexpr std::size_t blocks = k / 64;
	const auto x = random_floats(k, random);
	const auto steps = random_floats(outputs * blocks, random, 0.1f);
	const auto bias = random_floats(outputs, random);

	std::uniform_int_distribution<int> nibble(-8, 7);
	std::vector<int> values(outputs * k);
	for (auto& v : values) v = nibble(random);

	// Element j of a block in byte j's low nibble and element j + 32 in its high one, each plus 8.
	std::vector<std::uint8_t> packed(outputs * k / 2);
	for (std::size_t o = 0; o < outputs; ++o)
	{
		for (std::size_t b = 0; b < blocks; ++b)
		{
			for (std::size_t j = 0; j < 32; ++j)
			{
				const auto low = values[o * k + b * 64 + j] + 8;
				const auto high = values[o * k + b * 64 + j + 32] + 8;
				packed[o * k / 2 + b * 32 + j] = static_cast<std::uint8_t>(low | (high << 4));
			}
		}
	}

	std::vector<float> expected(outputs);
	for (std::size_t o = 0; o < outputs; ++o)
	{
		auto sum = static_cast<double>(bias[o]);
		for (std::size_t i = 0; i < k; ++i)
			sum += static_cast<double>(values[o * k + i]) * steps[o * blocks + i / 64] * x[i];
		expected[o] = static_cast<float>(sum);
	}

	each_target([&](const std::string&)
	{
		std::vector<float> y(outputs);
		fully_connected_q4(x.data(), k, packed.data(), steps.data(), outputs, bias.data(), y.data());
		CHECK(worst(expected, y.data()) < 1e-5);
	});
}

TEST("Should weigh colour to luma and sum rows exactly")
{
	std::mt19937 random(5);
	std::uniform_int_distribution<int> bytes(0, 255);

	// Lengths short of a vector, a vector, and more, so both the vector loop and the tail run.
	for (const std::size_t pixels : {1u, 15u, 32u, 77u, 1000u})
	{
		std::vector<std::uint8_t> bgrx(pixels * 4);
		for (auto& b : bgrx) b = static_cast<std::uint8_t>(bytes(random));

		std::vector<std::uint8_t> expected(pixels);
		for (std::size_t i = 0; i < pixels; ++i)
		{
			const auto* const p = bgrx.data() + i * 4;
			expected[i] = static_cast<std::uint8_t>((p[0] * 29 + p[1] * 150 + p[2] * 77 + 128) >> 8);
		}

		std::vector<std::uint16_t> acc(pixels);
		for (auto& a : acc) a = static_cast<std::uint16_t>(bytes(random));
		const std::uint16_t weight = 200;
		std::vector<std::uint16_t> summed(pixels);
		for (std::size_t i = 0; i < pixels; ++i) summed[i] = static_cast<std::uint16_t>(acc[i] + expected[i] * weight);

		each_target([&](const std::string&)
		{
			std::vector<std::uint8_t> luma(pixels);
			bgrx_to_luma(bgrx.data(), pixels, luma.data());
			CHECK(luma == expected);

			auto out = acc;
			accumulate_row(expected.data(), weight, out.data(), pixels);
			CHECK(out == summed);
		});
	}
}
