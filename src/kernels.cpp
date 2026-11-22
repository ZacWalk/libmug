// This file is part of libmug.
// Copyright 2026  Zac Walker
// SPDX-License-Identifier: MIT

// Purpose: The kernels both networks and the detector's input run, written once over Highway and compiled for each
// instruction set libmug dispatches to, the best the processor has chosen at run time. Each output's sum over its
// inputs runs in one order whatever the vector width, so the instruction sets differ by rounding alone: a fused
// multiply-add where the set has one. The pointwise kernel - nearly all of both networks' arithmetic - holds a tile
// of outputs in registers while it walks the inputs: six pixels by sixteen channels where sixteen vector registers
// hold them, fewer where there are eight.

// SSE2, x86's baseline, and AVX2; NEON on ARM. Each other set Highway offers would add a copy of every kernel:
// AVX-512's wider vectors do not speed these layers on most processors that have it, and SSE4 adds nothing they use.
#ifndef HWY_DISABLED_TARGETS
#define HWY_DISABLED_TARGETS                                                                                           \
	(HWY_SSSE3 | HWY_SSE4 | HWY_AVX3 | HWY_AVX3_DL | HWY_AVX3_ZEN4 | HWY_AVX3_SPR | HWY_AVX10_2 | HWY_SVE | HWY_SVE2 | \
	 HWY_SVE_256 | HWY_SVE2_128 | HWY_NEON_BF16)
#endif

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "kernels.cpp"
#include "hwy/foreach_target.h" // IWYU pragma: keep
#include "hwy/highway.h"

#include "kernels.h"

#include <algorithm>

HWY_BEFORE_NAMESPACE();

namespace libmug::detail::HWY_NAMESPACE
{
	namespace hn = hwy::HWY_NAMESPACE;

	using DF = hn::ScalableTag<float>;
	using VF = hn::Vec<DF>;

	// The rows of pixels one pointwise tile holds: as many as fill the vector registers with accumulators, leaving
	// a register for the broadcast input and one for the weights.
#if HWY_ARCH_X86_32
	constexpr std::size_t rows_of_two = 2;
	constexpr std::size_t rows_of_four = 1;
#else
	constexpr std::size_t rows_of_two = 6;
	constexpr std::size_t rows_of_four = 3;
#endif

	HWY_INLINE VF activate(const DF d, const VF v, const int act, const float* HWY_RESTRICT slope)
	{
		if (act == static_cast<int>(activation::relu)) return hn::Max(v, hn::Zero(d));
		if (act == static_cast<int>(activation::prelu))
			return hn::MulAdd(hn::LoadU(d, slope), hn::Min(v, hn::Zero(d)), hn::Max(v, hn::Zero(d)));
		return v;
	}

	// A tile of up to six pixels by one panel of sixteen outputs, where a vector holds eight floats.
	template <std::size_t kRows>
	HWY_INLINE void tile_of_two(const DF d, const float* HWY_RESTRICT a, const std::size_t a_stride,
	                            const std::size_t k, const float* HWY_RESTRICT b, const float* HWY_RESTRICT bias,
	                            const int act, const float* HWY_RESTRICT slope, float* HWY_RESTRICT c,
	                            const std::size_t c_stride)
	{
		constexpr std::size_t n = hn::MaxLanes(DF());
		const VF bias0 = hn::LoadU(d, bias);
		const VF bias1 = hn::LoadU(d, bias + n);
		VF c00 = bias0, c01 = bias1;
		[[maybe_unused]] VF c10 = bias0, c11 = bias1, c20 = bias0, c21 = bias1;
		[[maybe_unused]] VF c30 = bias0, c31 = bias1, c40 = bias0, c41 = bias1, c50 = bias0, c51 = bias1;

		for (std::size_t i = 0; i < k; ++i)
		{
			const VF w0 = hn::LoadU(d, b + i * panel_width);
			const VF w1 = hn::LoadU(d, b + i * panel_width + n);
			VF x = hn::Set(d, a[i]);
			c00 = hn::MulAdd(x, w0, c00);
			c01 = hn::MulAdd(x, w1, c01);

			if constexpr (kRows > 1)
			{
				x = hn::Set(d, a[a_stride + i]);
				c10 = hn::MulAdd(x, w0, c10);
				c11 = hn::MulAdd(x, w1, c11);
			}

			if constexpr (kRows > 2)
			{
				x = hn::Set(d, a[2 * a_stride + i]);
				c20 = hn::MulAdd(x, w0, c20);
				c21 = hn::MulAdd(x, w1, c21);
			}

			if constexpr (kRows > 3)
			{
				x = hn::Set(d, a[3 * a_stride + i]);
				c30 = hn::MulAdd(x, w0, c30);
				c31 = hn::MulAdd(x, w1, c31);
			}

			if constexpr (kRows > 4)
			{
				x = hn::Set(d, a[4 * a_stride + i]);
				c40 = hn::MulAdd(x, w0, c40);
				c41 = hn::MulAdd(x, w1, c41);
			}

			if constexpr (kRows > 5)
			{
				x = hn::Set(d, a[5 * a_stride + i]);
				c50 = hn::MulAdd(x, w0, c50);
				c51 = hn::MulAdd(x, w1, c51);
			}
		}

		const auto store = [&](const VF v0, const VF v1, float* HWY_RESTRICT row)
		{
			hn::StoreU(activate(d, v0, act, slope), d, row);
			hn::StoreU(activate(d, v1, act, slope + n), d, row + n);
		};

		store(c00, c01, c);
		if constexpr (kRows > 1) store(c10, c11, c + c_stride);
		if constexpr (kRows > 2) store(c20, c21, c + 2 * c_stride);
		if constexpr (kRows > 3) store(c30, c31, c + 3 * c_stride);
		if constexpr (kRows > 4) store(c40, c41, c + 4 * c_stride);
		if constexpr (kRows > 5) store(c50, c51, c + 5 * c_stride);
	}

	// A tile of up to three pixels by one panel of sixteen outputs, where a vector holds four floats.
	template <std::size_t kRows>
	HWY_INLINE void tile_of_four(const DF d, const float* HWY_RESTRICT a, const std::size_t a_stride,
	                             const std::size_t k, const float* HWY_RESTRICT b, const float* HWY_RESTRICT bias,
	                             const int act, const float* HWY_RESTRICT slope, float* HWY_RESTRICT c,
	                             const std::size_t c_stride)
	{
		constexpr std::size_t n = hn::MaxLanes(DF());
		const VF bias0 = hn::LoadU(d, bias);
		const VF bias1 = hn::LoadU(d, bias + n);
		const VF bias2 = hn::LoadU(d, bias + 2 * n);
		const VF bias3 = hn::LoadU(d, bias + 3 * n);
		VF c00 = bias0, c01 = bias1, c02 = bias2, c03 = bias3;
		[[maybe_unused]] VF c10 = bias0, c11 = bias1, c12 = bias2, c13 = bias3;
		[[maybe_unused]] VF c20 = bias0, c21 = bias1, c22 = bias2, c23 = bias3;

		for (std::size_t i = 0; i < k; ++i)
		{
			const float* HWY_RESTRICT w = b + i * panel_width;
			const VF x0 = hn::Set(d, a[i]);
			[[maybe_unused]] VF x1 = x0;
			[[maybe_unused]] VF x2 = x0;
			if constexpr (kRows > 1) x1 = hn::Set(d, a[a_stride + i]);
			if constexpr (kRows > 2) x2 = hn::Set(d, a[2 * a_stride + i]);

			VF wv = hn::LoadU(d, w);
			c00 = hn::MulAdd(x0, wv, c00);
			if constexpr (kRows > 1) c10 = hn::MulAdd(x1, wv, c10);
			if constexpr (kRows > 2) c20 = hn::MulAdd(x2, wv, c20);
			wv = hn::LoadU(d, w + n);
			c01 = hn::MulAdd(x0, wv, c01);
			if constexpr (kRows > 1) c11 = hn::MulAdd(x1, wv, c11);
			if constexpr (kRows > 2) c21 = hn::MulAdd(x2, wv, c21);
			wv = hn::LoadU(d, w + 2 * n);
			c02 = hn::MulAdd(x0, wv, c02);
			if constexpr (kRows > 1) c12 = hn::MulAdd(x1, wv, c12);
			if constexpr (kRows > 2) c22 = hn::MulAdd(x2, wv, c22);
			wv = hn::LoadU(d, w + 3 * n);
			c03 = hn::MulAdd(x0, wv, c03);
			if constexpr (kRows > 1) c13 = hn::MulAdd(x1, wv, c13);
			if constexpr (kRows > 2) c23 = hn::MulAdd(x2, wv, c23);
		}

		const auto store = [&](const VF v0, const VF v1, const VF v2, const VF v3, float* HWY_RESTRICT row)
		{
			hn::StoreU(activate(d, v0, act, slope), d, row);
			hn::StoreU(activate(d, v1, act, slope + n), d, row + n);
			hn::StoreU(activate(d, v2, act, slope + 2 * n), d, row + 2 * n);
			hn::StoreU(activate(d, v3, act, slope + 3 * n), d, row + 3 * n);
		};

		store(c00, c01, c02, c03, c);
		if constexpr (kRows > 1) store(c10, c11, c12, c13, c + c_stride);
		if constexpr (kRows > 2) store(c20, c21, c22, c23, c + 2 * c_stride);
	}

	// The rows left over after the full tiles, fewer than kRows of them.
	template <std::size_t kRows, bool kTwo>
	HWY_INLINE void remaining_rows(const DF d, const std::size_t rows, const float* HWY_RESTRICT a,
	                               const std::size_t a_stride, const std::size_t k, const float* HWY_RESTRICT b,
	                               const float* HWY_RESTRICT bias, const int act, const float* HWY_RESTRICT slope,
	                               float* HWY_RESTRICT c, const std::size_t c_stride)
	{
		if constexpr (kRows > 1)
		{
			if (rows == kRows - 1)
			{
				if constexpr (kTwo) tile_of_two<kRows - 1>(d, a, a_stride, k, b, bias, act, slope, c, c_stride);
				else tile_of_four<kRows - 1>(d, a, a_stride, k, b, bias, act, slope, c, c_stride);
				return;
			}

			remaining_rows<kRows - 1, kTwo>(d, rows, a, a_stride, k, b, bias, act, slope, c, c_stride);
		}
	}

	// One panel's outputs for `pixels` pixels from `in`, a tile of rows at a time.
	HWY_INLINE void panel_rows(const DF d, const float* HWY_RESTRICT in, const std::size_t in_stride,
	                           const std::size_t pixels, const std::size_t k, const float* HWY_RESTRICT b,
	                           const float* HWY_RESTRICT bp, const int act, const float* HWY_RESTRICT sp,
	                           float* HWY_RESTRICT cp, const std::size_t out_stride)
	{
		constexpr std::size_t n = hn::MaxLanes(DF());

		if constexpr (n == 8)
		{
			std::size_t r = 0;
			for (; r + rows_of_two <= pixels; r += rows_of_two)
				tile_of_two<rows_of_two>(d, in + r * in_stride, in_stride, k, b, bp, act, sp, cp + r * out_stride,
				                         out_stride);
			remaining_rows<rows_of_two, true>(d, pixels - r, in + r * in_stride, in_stride, k, b, bp, act, sp,
			                                  cp + r * out_stride, out_stride);
		}
		else if constexpr (n == 4)
		{
			std::size_t r = 0;
			for (; r + rows_of_four <= pixels; r += rows_of_four)
				tile_of_four<rows_of_four>(d, in + r * in_stride, in_stride, k, b, bp, act, sp, cp + r * out_stride,
				                           out_stride);
			remaining_rows<rows_of_four, false>(d, pixels - r, in + r * in_stride, in_stride, k, b, bp, act, sp,
			                                    cp + r * out_stride, out_stride);
		}
		else
		{
			// Any other width: a pixel at a time, a vector at a time.
			const std::size_t lanes = hn::Lanes(d);
			for (std::size_t r = 0; r < pixels; ++r)
			{
				const float* HWY_RESTRICT a = in + r * in_stride;
				for (std::size_t j = 0; j < panel_width; j += lanes)
				{
					VF acc = hn::LoadU(d, bp + j);
					for (std::size_t i = 0; i < k; ++i)
						acc = hn::MulAdd(hn::Set(d, a[i]), hn::LoadU(d, b + i * panel_width + j), acc);
					hn::StoreU(activate(d, acc, act, sp + j), d, cp + r * out_stride + j);
				}
			}
		}
	}

	void pointwise_kernel(const float* HWY_RESTRICT in, const std::size_t in_stride, const std::size_t pixels,
	                      const std::size_t k, const float* HWY_RESTRICT weights, const std::size_t panels,
	                      const float* HWY_RESTRICT bias, const int act, const float* HWY_RESTRICT slopes,
	                      float* HWY_RESTRICT out, const std::size_t out_stride)
	{
		const DF d;
		static const float no_slopes[panel_width] = {};

		// Each panel reads every pixel's inputs. Where they overflow the cache and the weights fit it, the pixels
		// are taken a block of some 64 KiB of inputs at a time, whole tiles of rows, and each block is read for
		// every panel before the next; otherwise every pixel is read for one panel before the next.
		constexpr std::size_t cached = 16384;
		const auto blocked = pixels * k > cached && panels * panel_width * k <= 4 * cached;
		const auto block = blocked ? std::max(rows_of_two, cached / k / rows_of_two * rows_of_two) : pixels;

		for (std::size_t r0 = 0; r0 < pixels; r0 += block)
		{
			const auto count = std::min(block, pixels - r0);

			for (std::size_t p = 0; p < panels; ++p)
			{
				panel_rows(d, in + r0 * in_stride, in_stride, count, k, weights + p * k * panel_width,
				           bias + p * panel_width, act, slopes ? slopes + p * panel_width : no_slopes,
				           out + r0 * out_stride + p * panel_width, out_stride);
			}
		}
	}

	void depthwise_kernel(const float* HWY_RESTRICT in, const int height, const int width, const std::size_t channels,
	                      const int stride, const float* HWY_RESTRICT weights, const float* HWY_RESTRICT bias,
	                      const int act, const float* HWY_RESTRICT slopes, float* HWY_RESTRICT out,
	                      const int out_height, const int out_width)
	{
		const DF d;
		const std::size_t n = hn::Lanes(d);
		const std::size_t row_stride = static_cast<std::size_t>(width) * channels;

		for (int oy = 0; oy < out_height; ++oy)
		{
			const int y0 = oy * stride - 1;
			const int ky0 = y0 < 0 ? -y0 : 0;
			const int ky1 = std::min(3, height - y0);

			for (int ox = 0; ox < out_width; ++ox)
			{
				const int x0 = ox * stride - 1;
				const int kx0 = x0 < 0 ? -x0 : 0;
				const int kx1 = std::min(3, width - x0);
				float* HWY_RESTRICT o = out + (static_cast<std::size_t>(oy) * out_width + ox) * channels;
				// The pixel at (y0, x0), which may lie one row or column before the tensor: only taps inside it
				// are read.
				const std::ptrdiff_t origin = (static_cast<std::ptrdiff_t>(y0) * width + x0) *
				                              static_cast<std::ptrdiff_t>(channels);

				if (ky0 == 0 && kx0 == 0 && ky1 == 3 && kx1 == 3)
				{
					const float* HWY_RESTRICT p = in + origin;
					for (std::size_t c = 0; c < channels; c += n)
					{
						VF acc = hn::LoadU(d, bias + c);
						acc = hn::MulAdd(hn::LoadU(d, p + c), hn::LoadU(d, weights + c), acc);
						acc = hn::MulAdd(hn::LoadU(d, p + channels + c), hn::LoadU(d, weights + channels + c), acc);
						acc = hn::MulAdd(hn::LoadU(d, p + 2 * channels + c), hn::LoadU(d, weights + 2 * channels + c),
						                 acc);
						const float* HWY_RESTRICT q = p + row_stride;
						acc = hn::MulAdd(hn::LoadU(d, q + c), hn::LoadU(d, weights + 3 * channels + c), acc);
						acc = hn::MulAdd(hn::LoadU(d, q + channels + c), hn::LoadU(d, weights + 4 * channels + c), acc);
						acc = hn::MulAdd(hn::LoadU(d, q + 2 * channels + c), hn::LoadU(d, weights + 5 * channels + c),
						                 acc);
						const float* HWY_RESTRICT s = q + row_stride;
						acc = hn::MulAdd(hn::LoadU(d, s + c), hn::LoadU(d, weights + 6 * channels + c), acc);
						acc = hn::MulAdd(hn::LoadU(d, s + channels + c), hn::LoadU(d, weights + 7 * channels + c), acc);
						acc = hn::MulAdd(hn::LoadU(d, s + 2 * channels + c), hn::LoadU(d, weights + 8 * channels + c),
						                 acc);
						hn::StoreU(activate(d, acc, act, slopes ? slopes + c : slopes), d, o + c);
					}

					continue;
				}

				for (std::size_t c = 0; c < channels; c += n)
				{
					VF acc = hn::LoadU(d, bias + c);
					for (int ky = ky0; ky < ky1; ++ky)
					{
						for (int kx = kx0; kx < kx1; ++kx)
						{
							const float* HWY_RESTRICT p = in +
							                              (origin + (static_cast<std::ptrdiff_t>(ky) * width + kx) *
							                                            static_cast<std::ptrdiff_t>(channels));
							acc = hn::MulAdd(hn::LoadU(d, p + c),
							                 hn::LoadU(d,
							                           weights + static_cast<std::size_t>(ky * 3 + kx) * channels + c),
							                 acc);
						}
					}
					hn::StoreU(activate(d, acc, act, slopes ? slopes + c : slopes), d, o + c);
				}
			}
		}
	}

	void max_pool_kernel(const float* HWY_RESTRICT in, const int height, const int width, const std::size_t channels,
	                     float* HWY_RESTRICT out, const int out_height, const int out_width)
	{
		const DF d;
		const std::size_t n = hn::Lanes(d);

		for (int oy = 0; oy < out_height; ++oy)
		{
			const int y0 = oy * 2;
			const int y1 = std::min(y0 + 2, height);

			for (int ox = 0; ox < out_width; ++ox)
			{
				const int x0 = ox * 2;
				const int x1 = std::min(x0 + 2, width);
				float* HWY_RESTRICT o = out + (static_cast<std::size_t>(oy) * out_width + ox) * channels;

				for (std::size_t c = 0; c < channels; c += n)
				{
					VF m = hn::LoadU(d, in + (static_cast<std::size_t>(y0) * width + x0) * channels + c);
					for (int y = y0; y < y1; ++y)
					{
						for (int x = x0; x < x1; ++x)
							m = hn::Max(m, hn::LoadU(d, in + (static_cast<std::size_t>(y) * width + x) * channels + c));
					}
					hn::StoreU(m, d, o + c);
				}
			}
		}
	}

	// In place where out is large.
	void upsample_add_kernel(const float* HWY_RESTRICT small, const int small_width, const float* large,
	                         const int height, const int width, const std::size_t channels, float* out)
	{
		const DF d;
		const std::size_t n = hn::Lanes(d);

		for (int y = 0; y < height; ++y)
		{
			for (int x = 0; x < width; ++x)
			{
				const float* HWY_RESTRICT s = small +
				                              (static_cast<std::size_t>(y / 2) * small_width + x / 2) * channels;
				const std::size_t at = (static_cast<std::size_t>(y) * width + x) * channels;
				for (std::size_t c = 0; c < channels; c += n)
					hn::StoreU(hn::Add(hn::LoadU(d, s + c), hn::LoadU(d, large + at + c)), d, out + at + c);
			}
		}
	}

	// Four outputs at a time share each load of x, and each keeps its own chain of sums. The nibbles hold each
	// integer plus 8: a block's sum is taken over the nibbles as stored, and 8 times the block's sum of x taken
	// from it once, rather than 8 from every weight.
	void fully_connected_q4_kernel(const float* HWY_RESTRICT x, const std::size_t k, const std::uint8_t* HWY_RESTRICT q,
	                               const float* HWY_RESTRICT steps, const std::size_t outputs,
	                               const float* HWY_RESTRICT bias, float* HWY_RESTRICT y)
	{
		const DF d;
		const hn::Rebind<std::int32_t, DF> di;
		const hn::Rebind<std::uint8_t, DF> du8;
		const std::size_t n = hn::Lanes(d);
		const std::size_t blocks = k / 64;
		const std::size_t row_bytes = k / 2;
		const auto eight = hn::Set(d, 8.0f);

		// Each byte's low nibble is the byte less its high nibble shifted back: a mask would be a vector constant,
		// which MSVC keeps in memory half by half and reads back whole at every use, stalling each one.
		std::size_t o = 0;
		for (; o + 4 <= outputs; o += 4)
		{
			const std::uint8_t* HWY_RESTRICT r0 = q + o * row_bytes;
			const std::uint8_t* HWY_RESTRICT r1 = r0 + row_bytes;
			const std::uint8_t* HWY_RESTRICT r2 = r1 + row_bytes;
			const std::uint8_t* HWY_RESTRICT r3 = r2 + row_bytes;
			VF t0 = hn::Zero(d), t1 = hn::Zero(d), t2 = hn::Zero(d), t3 = hn::Zero(d);

			for (std::size_t b = 0; b < blocks; ++b)
			{
				const float* HWY_RESTRICT xb = x + b * 64;
				const std::size_t at = b * 32;
				VF a0 = hn::Zero(d), a1 = hn::Zero(d), a2 = hn::Zero(d), a3 = hn::Zero(d), sum = hn::Zero(d);

				for (std::size_t j = 0; j < 32; j += n)
				{
					const VF xl = hn::LoadU(d, xb + j);
					const VF xh = hn::LoadU(d, xb + 32 + j);
					sum = hn::Add(sum, hn::Add(xl, xh));
					const auto v0 = hn::PromoteTo(di, hn::LoadU(du8, r0 + at + j));
					const auto v1 = hn::PromoteTo(di, hn::LoadU(du8, r1 + at + j));
					const auto v2 = hn::PromoteTo(di, hn::LoadU(du8, r2 + at + j));
					const auto v3 = hn::PromoteTo(di, hn::LoadU(du8, r3 + at + j));
					const auto h0 = hn::ShiftRight<4>(v0);
					const auto h1 = hn::ShiftRight<4>(v1);
					const auto h2 = hn::ShiftRight<4>(v2);
					const auto h3 = hn::ShiftRight<4>(v3);
					a0 = hn::MulAdd(hn::ConvertTo(d, hn::Sub(v0, hn::ShiftLeft<4>(h0))), xl, a0);
					a1 = hn::MulAdd(hn::ConvertTo(d, hn::Sub(v1, hn::ShiftLeft<4>(h1))), xl, a1);
					a2 = hn::MulAdd(hn::ConvertTo(d, hn::Sub(v2, hn::ShiftLeft<4>(h2))), xl, a2);
					a3 = hn::MulAdd(hn::ConvertTo(d, hn::Sub(v3, hn::ShiftLeft<4>(h3))), xl, a3);
					a0 = hn::MulAdd(hn::ConvertTo(d, h0), xh, a0);
					a1 = hn::MulAdd(hn::ConvertTo(d, h1), xh, a1);
					a2 = hn::MulAdd(hn::ConvertTo(d, h2), xh, a2);
					a3 = hn::MulAdd(hn::ConvertTo(d, h3), xh, a3);
				}

				const float* HWY_RESTRICT s = steps + o * blocks + b;
				t0 = hn::MulAdd(hn::Set(d, s[0]), hn::NegMulAdd(eight, sum, a0), t0);
				t1 = hn::MulAdd(hn::Set(d, s[blocks]), hn::NegMulAdd(eight, sum, a1), t1);
				t2 = hn::MulAdd(hn::Set(d, s[2 * blocks]), hn::NegMulAdd(eight, sum, a2), t2);
				t3 = hn::MulAdd(hn::Set(d, s[3 * blocks]), hn::NegMulAdd(eight, sum, a3), t3);
			}

			y[o] = bias[o] + hn::ReduceSum(d, t0);
			y[o + 1] = bias[o + 1] + hn::ReduceSum(d, t1);
			y[o + 2] = bias[o + 2] + hn::ReduceSum(d, t2);
			y[o + 3] = bias[o + 3] + hn::ReduceSum(d, t3);
		}

		for (; o < outputs; ++o)
		{
			const std::uint8_t* HWY_RESTRICT row = q + o * row_bytes;
			VF total = hn::Zero(d);

			for (std::size_t b = 0; b < blocks; ++b)
			{
				const float* HWY_RESTRICT xb = x + b * 64;
				VF acc = hn::Zero(d), sum = hn::Zero(d);
				for (std::size_t j = 0; j < 32; j += n)
				{
					const VF xl = hn::LoadU(d, xb + j);
					const VF xh = hn::LoadU(d, xb + 32 + j);
					sum = hn::Add(sum, hn::Add(xl, xh));
					const auto v = hn::PromoteTo(di, hn::LoadU(du8, row + b * 32 + j));
					const auto h = hn::ShiftRight<4>(v);
					acc = hn::MulAdd(hn::ConvertTo(d, hn::Sub(v, hn::ShiftLeft<4>(h))), xl, acc);
					acc = hn::MulAdd(hn::ConvertTo(d, h), xh, acc);
				}
				total = hn::MulAdd(hn::Set(d, steps[o * blocks + b]), hn::NegMulAdd(eight, sum, acc), total);
			}

			y[o] = bias[o] + hn::ReduceSum(d, total);
		}
	}

	// The luma of n pixels as 32-bit lanes: each pixel one lane, its blue and red, then its green, as pairs of
	// 16-bit lanes, each pair's weighted sum one multiply-add. Whole-vector operations only, and constants made where
	// they are used: MSVC keeps a vector it carries across a loop in memory half by half and reads it back whole,
	// stalling every use, and Highway's interleaved loads do the same.
	template <class D32>
	HWY_INLINE hn::Vec<hn::RebindToSigned<D32>> luma_sums(const D32 d32, const std::uint8_t* HWY_RESTRICT p)
	{
		const hn::RebindToSigned<D32> di32;
		const hn::Repartition<std::int16_t, D32> di16;
		const hn::Repartition<std::uint8_t, D32> d8;
		const auto v = hn::BitCast(d32, hn::LoadU(d8, p));
		const auto pairs = hn::Set(d32, 0x00FF00FFu);
		const auto blue_red = hn::BitCast(di16, hn::And(v, pairs));
		const auto green = hn::BitCast(di16, hn::And(hn::ShiftRight<8>(v), pairs));
		const auto sums = hn::Add(hn::WidenMulPairwiseAdd(di32, blue_red,
		                                                  hn::BitCast(di16, hn::Set(d32, 29u | (77u << 16)))),
		                          hn::WidenMulPairwiseAdd(di32, green, hn::BitCast(di16, hn::Set(d32, 150u))));
		return hn::ShiftRight<8>(hn::Add(sums, hn::Set(di32, 128)));
	}

	void bgrx_to_luma_kernel(const std::uint8_t* HWY_RESTRICT bgrx, const std::size_t pixels,
	                         std::uint8_t* HWY_RESTRICT luma)
	{
		const hn::ScalableTag<std::uint32_t> d32;
		const hn::Repartition<std::int16_t, decltype(d32)> di16;
		const hn::Repartition<std::uint8_t, decltype(d32)> d8;
		const std::size_t n = hn::Lanes(d32);
		std::size_t i = 0;

		for (; i + 4 * n <= pixels; i += 4 * n)
		{
			const auto s0 = luma_sums(d32, bgrx + 4 * i);
			const auto s1 = luma_sums(d32, bgrx + 4 * (i + n));
			const auto s2 = luma_sums(d32, bgrx + 4 * (i + 2 * n));
			const auto s3 = luma_sums(d32, bgrx + 4 * (i + 3 * n));
			hn::StoreU(hn::OrderedDemote2To(d8, hn::OrderedDemote2To(di16, s0, s1), hn::OrderedDemote2To(di16, s2, s3)),
			           d8, luma + i);
		}

		for (; i < pixels; ++i)
		{
			const auto* p = bgrx + 4 * i;
			luma[i] = static_cast<std::uint8_t>((p[0] * 29 + p[1] * 150 + p[2] * 77 + 128) >> 8);
		}
	}

	void accumulate_row_kernel(const std::uint8_t* HWY_RESTRICT row, const std::uint16_t weight,
	                           std::uint16_t* HWY_RESTRICT acc, const std::size_t count)
	{
		const hn::ScalableTag<std::uint16_t> d16;
		const hn::Rebind<std::uint8_t, decltype(d16)> d8;
		const std::size_t n = hn::Lanes(d16);
		std::size_t x = 0;

		// The weight made in the loop, which MSVC then keeps in a register (bgrx_to_luma says why).
		for (; x + n <= count; x += n)
		{
			const auto w = hn::Set(d16, weight);
			hn::StoreU(hn::Add(hn::LoadU(d16, acc + x), hn::Mul(hn::PromoteTo(d16, hn::LoadU(d8, row + x)), w)), d16,
			           acc + x);
		}

		for (; x < count; ++x) acc[x] = static_cast<std::uint16_t>(acc[x] + row[x] * weight);
	}
}

HWY_AFTER_NAMESPACE();

#if HWY_ONCE

namespace libmug::detail
{
	HWY_EXPORT(pointwise_kernel);
	HWY_EXPORT(depthwise_kernel);
	HWY_EXPORT(max_pool_kernel);
	HWY_EXPORT(upsample_add_kernel);
	HWY_EXPORT(fully_connected_q4_kernel);
	HWY_EXPORT(bgrx_to_luma_kernel);
	HWY_EXPORT(accumulate_row_kernel);

	void pointwise(const float* in, const std::size_t in_stride, const std::size_t pixels, const std::size_t k,
	               const float* weights, const std::size_t panels, const float* bias, const activation act,
	               const float* slopes, float* out, const std::size_t out_stride)
	{
		HWY_DYNAMIC_DISPATCH(pointwise_kernel)
		(in, in_stride, pixels, k, weights, panels, bias, static_cast<int>(act), slopes, out, out_stride);
	}

	void depthwise(const float* in, const int height, const int width, const std::size_t channels, const int stride,
	               const float* weights, const float* bias, const activation act, const float* slopes, float* out,
	               const int out_height, const int out_width)
	{
		HWY_DYNAMIC_DISPATCH(depthwise_kernel)
		(in, height, width, channels, stride, weights, bias, static_cast<int>(act), slopes, out, out_height, out_width);
	}

	void max_pool(const float* in, const int height, const int width, const std::size_t channels, float* out,
	              const int out_height, const int out_width)
	{
		HWY_DYNAMIC_DISPATCH(max_pool_kernel)(in, height, width, channels, out, out_height, out_width);
	}

	void upsample_add(const float* small, const int small_width, const float* large, const int height, const int width,
	                  const std::size_t channels, float* out)
	{
		HWY_DYNAMIC_DISPATCH(upsample_add_kernel)(small, small_width, large, height, width, channels, out);
	}

	void fully_connected_q4(const float* x, const std::size_t k, const std::uint8_t* q, const float* steps,
	                        const std::size_t outputs, const float* bias, float* y)
	{
		HWY_DYNAMIC_DISPATCH(fully_connected_q4_kernel)(x, k, q, steps, outputs, bias, y);
	}

	void bgrx_to_luma(const std::uint8_t* bgrx, const std::size_t pixels, std::uint8_t* luma)
	{
		HWY_DYNAMIC_DISPATCH(bgrx_to_luma_kernel)(bgrx, pixels, luma);
	}

	void accumulate_row(const std::uint8_t* row, const std::uint16_t weight, std::uint16_t* acc,
	                    const std::size_t count)
	{
		HWY_DYNAMIC_DISPATCH(accumulate_row_kernel)(row, weight, acc, count);
	}

	std::vector<std::int64_t> targets()
	{
		return hwy::SupportedAndGeneratedTargets();
	}

	const char* target_name(const std::int64_t target)
	{
		return hwy::TargetName(target);
	}

	void use_target(const std::int64_t target)
	{
		hwy::SetSupportedTargetsForTest(target);
	}
}

#endif
