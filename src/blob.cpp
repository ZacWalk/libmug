// This file is part of libmug.
// Copyright 2026  Zac Walker
// SPDX-License-Identifier: MIT

// Purpose: Reading the blob tools/models.py writes: its header, each tensor's header bounded by the bytes that are
// there, and the conversions from half precision and from the quantized encodings. Every read checks its size, so a
// damaged blob refuses to load rather than reading past its end.

#include "blob.h"

#include <bit>
#include <cstring>

namespace libmug::detail
{
	static_assert(std::endian::native == std::endian::little, "the blob holds its values little-endian");

	namespace
	{
		constexpr std::uint32_t magic = 0x3147554D;

		std::uint32_t u32(const std::uint8_t* p) noexcept
		{
			std::uint32_t v;
			std::memcpy(&v, p, sizeof(v));
			return v;
		}

		constexpr std::size_t pad4(const std::size_t n) noexcept
		{
			return (n + 3) & ~std::size_t{3};
		}
	}

	std::size_t tensor::count() const noexcept
	{
		std::size_t n = rank > 0 ? 1 : 0;
		for (std::uint32_t i = 0; i < rank; ++i) n *= dims[i];
		return n;
	}

	bool blob::read(const std::uint64_t* words, const std::size_t size)
	{
		_tensors.clear();
		const auto* const bytes = reinterpret_cast<const std::uint8_t*>(words);
		if (!words || size < 8 || u32(bytes) != magic) return false;

		const auto count = u32(bytes + 4);
		std::size_t pos = 8;
		const auto have = [&](const std::size_t n)
		{
			return n <= size && pos <= size - n;
		};

		for (std::uint32_t i = 0; i < count; ++i)
		{
			tensor t;
			if (!have(4)) return false;
			const auto name_length = u32(bytes + pos);
			pos += 4;
			if (!have(pad4(name_length))) return false;
			t.name = std::string_view(reinterpret_cast<const char*>(bytes + pos), name_length);
			pos += pad4(name_length);

			if (!have(12)) return false;
			t.kind = static_cast<encoding>(u32(bytes + pos));
			t.block = u32(bytes + pos + 4);
			t.rank = u32(bytes + pos + 8);
			pos += 12;
			if (t.rank == 0 || t.rank > t.dims.size() || !have(4 * std::size_t{t.rank})) return false;
			for (std::uint32_t d = 0; d < t.rank; ++d) t.dims[d] = u32(bytes + pos + 4 * d);
			pos += 4 * std::size_t{t.rank};

			if (!have(4)) return false;
			t.bytes = u32(bytes + pos);
			pos += 4;
			if (!have(pad4(t.bytes))) return false;
			t.data = bytes + pos;
			pos += pad4(t.bytes);
			_tensors.push_back(t);
		}

		return true;
	}

	const tensor* blob::find(const std::string_view name) const noexcept
	{
		for (const auto& t : _tensors)
		{
			if (t.name == name) return &t;
		}

		return nullptr;
	}

	float half_to_float(const std::uint16_t h) noexcept
	{
		const std::uint32_t sign = (h & 0x8000u) << 16;
		const std::uint32_t exponent = (h >> 10) & 0x1Fu;
		std::uint32_t mantissa = h & 0x3FFu;
		std::uint32_t bits;

		if (exponent == 0x1F)
		{
			bits = sign | 0x7F800000u | (mantissa << 13);
		}
		else if (exponent != 0)
		{
			bits = sign | ((exponent + 112) << 23) | (mantissa << 13);
		}
		else if (mantissa == 0)
		{
			bits = sign;
		}
		else
		{
			// A subnormal half is a normal float: shift its mantissa up until its leading one is implicit.
			std::uint32_t e = 113;
			while ((mantissa & 0x400u) == 0)
			{
				mantissa <<= 1;
				--e;
			}
			bits = sign | (e << 23) | ((mantissa & 0x3FFu) << 13);
		}

		return std::bit_cast<float>(bits);
	}

	bool read_floats(const tensor& t, const std::span<float> out)
	{
		if (t.count() != out.size()) return false;

		if (t.kind == encoding::f32)
		{
			if (t.bytes < out.size() * 4) return false;
			std::memcpy(out.data(), t.data, out.size() * 4);
			return true;
		}

		if (t.kind == encoding::f16)
		{
			if (t.bytes < out.size() * 2) return false;
			for (std::size_t i = 0; i < out.size(); ++i)
			{
				std::uint16_t h;
				std::memcpy(&h, t.data + 2 * i, 2);
				out[i] = half_to_float(h);
			}
			return true;
		}

		return false;
	}

	bool read_ints(const tensor& t, const std::span<std::int32_t> out)
	{
		if (t.kind != encoding::i32 || t.count() != out.size() || t.bytes < out.size() * 4) return false;
		std::memcpy(out.data(), t.data, out.size() * 4);
		return true;
	}

	bool read_q8(const tensor& t, const std::size_t rows, const std::size_t cols, const std::span<float> out)
	{
		if (t.kind != encoding::q8 || t.rank != 2 || t.dim(0) != rows || t.dim(1) != cols || out.size() != rows * cols)
			return false;
		if (t.block == 0 || cols % t.block != 0) return false;

		const auto blocks = cols / t.block;
		const auto steps_at = pad4(rows * cols);
		if (t.bytes < steps_at + rows * blocks * 2) return false;

		for (std::size_t r = 0; r < rows; ++r)
		{
			for (std::size_t b = 0; b < blocks; ++b)
			{
				std::uint16_t h;
				std::memcpy(&h, t.data + steps_at + 2 * (r * blocks + b), 2);
				const auto step = half_to_float(h);
				const auto first = r * cols + b * t.block;
				for (std::size_t j = 0; j < t.block; ++j)
				{
					out[first + j] = static_cast<float>(static_cast<std::int8_t>(t.data[first + j])) * step;
				}
			}
		}

		return true;
	}

	bool read_q4(const tensor& t, const std::size_t rows, const std::size_t cols, q4_values& out)
	{
		if (t.kind != encoding::q4 || t.rank != 2 || t.dim(0) != rows || t.dim(1) != cols || t.block != 64)
			return false;
		if (cols % 64 != 0) return false;

		const auto blocks = cols / 64;
		const auto steps_at = pad4(rows * cols / 2);
		if (t.bytes < steps_at + rows * blocks * 2) return false;

		out.values = t.data;
		out.steps.resize(rows * blocks);
		for (std::size_t i = 0; i < out.steps.size(); ++i)
		{
			std::uint16_t h;
			std::memcpy(&h, t.data + steps_at + 2 * i, 2);
			out.steps[i] = half_to_float(h);
		}

		return true;
	}
}
