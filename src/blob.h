// This file is part of libmug.
// Copyright 2026  Zac Walker
// SPDX-License-Identifier: MIT

// Purpose: Reading a network's weights from the blob tools/models.py writes and the build compiles in: its named
// tensors, each read as single precision, or for SFace's quantized layers as their integers and steps.
// docs/design.md#the-blob owns the format.

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

namespace libmug::detail
{
	enum class encoding : std::uint32_t
	{
		f32 = 0,
		f16 = 1,
		// Signed bytes in blocks along each row, then each block's step at half precision.
		q8 = 2,
		// 4-bit integers plus 8, two to a byte, in blocks of 64 along each row: element j of a block in byte j's
		// low nibble and element j + 32 in its high one; then each block's step at half precision.
		q4 = 3,
		i32 = 4,
	};

	struct tensor
	{
		std::string_view name;
		encoding kind = encoding::f32;
		std::uint32_t block = 0;
		std::uint32_t rank = 0;
		std::array<std::uint32_t, 4> dims{};
		const std::uint8_t* data = nullptr;
		std::size_t bytes = 0;

		std::uint32_t dim(const std::size_t i) const noexcept { return i < rank ? dims[i] : 0; }
		std::size_t count() const noexcept;
	};

	class blob
	{
	public:
		// False for bytes that are not a blob this build reads.
		bool read(const std::uint64_t* words, std::size_t size);

		const tensor* find(std::string_view name) const noexcept;

	private:
		std::vector<tensor> _tensors;
	};

	float half_to_float(std::uint16_t h) noexcept;

	// An f32 or f16 tensor of exactly out.size() values, as floats.
	bool read_floats(const tensor& t, std::span<float> out);
	// An i32 tensor of exactly out.size() values.
	bool read_ints(const tensor& t, std::span<std::int32_t> out);
	// A q8 tensor of rows by cols, its values times their blocks' steps, row by row.
	bool read_q8(const tensor& t, std::size_t rows, std::size_t cols, std::span<float> out);

	// A q4 tensor of rows by cols, its blocks of 64 as stored and their steps as floats.
	struct q4_values
	{
		const std::uint8_t* values = nullptr;
		std::vector<float> steps;
	};

	bool read_q4(const tensor& t, std::size_t rows, std::size_t cols, q4_values& out);
}
