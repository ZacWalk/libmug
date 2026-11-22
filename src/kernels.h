// This file is part of libmug.
// Copyright 2026  Zac Walker
// SPDX-License-Identifier: MIT

// Purpose: The kernels both networks and the detector's input run, each dispatched at run time to the best
// instruction set the processor has that kernels.cpp is compiled for. Tensors are rows of pixels, each pixel its
// channels together - a multiple of 16 of them, the padding zero - so every kernel vectorizes across channels.

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace libmug::detail
{
	// The output channels one panel of packed pointwise weights holds: the panel is that many columns of k rows.
	constexpr std::size_t panel_width = 16;

	enum class activation : int
	{
		none = 0,
		relu = 1,
		// A slope a channel for values below zero.
		prelu = 2,
	};

	// A 1x1 convolution, or any product of pixels by weights: out[p][o] = act(bias[o] + sum over i < k of
	// in[p][i] w[i][o]), for every pixel p below pixels and every output o below panels * 16. The weights are
	// `panels` panels of k rows of 16, the bias and slopes `panels` * 16 values, and the strides are in floats.
	void pointwise(const float* in, std::size_t in_stride, std::size_t pixels, std::size_t k, const float* weights,
	               std::size_t panels, const float* bias, activation act, const float* slopes, float* out,
	               std::size_t out_stride);

	// A 3x3 depthwise convolution, padded by 1, of stride 1 or 2, over `channels` channels a pixel - a multiple of
	// 16 - its weights nine rows of them, one a tap, top left first.
	void depthwise(const float* in, int height, int width, std::size_t channels, int stride, const float* weights,
	               const float* bias, activation act, const float* slopes, float* out, int out_height, int out_width);

	// The largest of each two by two pixels, those past the edge left out.
	void max_pool(const float* in, int height, int width, std::size_t channels, float* out, int out_height,
	              int out_width);

	// out = the small tensor, each pixel repeated two by two, plus the large one, its size twice the small one's. out
	// may be large itself.
	void upsample_add(const float* small, int small_width, const float* large, int height, int width,
	                  std::size_t channels, float* out);

	// A fully connected layer of 4-bit weights, stored as tensor q4: y[o] = bias[o] + sum over blocks b of
	// steps[o][b] times the sum over j < 64 of q[o][b][j] x[64 b + j]. k is a multiple of 64.
	void fully_connected_q4(const float* x, std::size_t k, const std::uint8_t* q, const float* steps,
	                        std::size_t outputs, const float* bias, float* y);

	// Luma, BT.601's weights of blue, green and red in eighths of 256 with rounding, of `pixels` packed pixels.
	void bgrx_to_luma(const std::uint8_t* bgrx, std::size_t pixels, std::uint8_t* luma);

	// acc[x] += row[x] * weight for x below count: one source row's part of an area reduction's output row.
	void accumulate_row(const std::uint8_t* row, std::uint16_t weight, std::uint16_t* acc, std::size_t count);

	// For the tests: the instruction sets this build dispatches to that this processor runs, their names, and the
	// one to use - 0 for the best.
	std::vector<std::int64_t> targets();
	const char* target_name(std::int64_t target);
	void use_target(std::int64_t target);
}
