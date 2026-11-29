// This file is part of libmug.
// Copyright 2026  Zac Walker
// SPDX-License-Identifier: MIT

// Purpose: How libmug says a call failed. Every call that can fail answers a result: what was asked for, or the
// error that says why there is none. Nothing in libmug throws, but for allocation failure.

#pragma once

#include <cstdint>
#include <utility>

namespace libmug
{
	// Why a call failed, for an application to act on or log.
	enum class error : std::uint8_t
	{
		none = 0,
		// The view holds no picture libmug reads: a format it does not know, a size of zero, a stride shorter than a
		// row, or no plane where the format needs one.
		invalid_view,
		// A size or a plane the call cannot take: a reduction larger than the picture, a plane shorter than its size.
		invalid_argument,
		// Geometry with no answer: landmarks that all coincide, or a map that collapses the plane or is not finite.
		degenerate,
		// More of a face's crop lies past the picture's edge than the call allows.
		outside,
		// The network gave nothing finite.
		not_finite,
		// The weights compiled into this build could not be read.
		damaged_model,
	};

	// A sentence in English saying what an error means, for a log or a message.
	const char* describe(error e) noexcept;

	// A value, or the error that says why there is none. value() of a failure is a default T, so a caller that
	// ignores the error still reads a valid object: no faces, a zero vector.
	template <class T = void> class [[nodiscard]] result
	{
	public:
		result(T value) : _value(std::move(value)) {}
		result(const libmug::error e) noexcept : _error(e) {}

		bool has_value() const noexcept { return _error == libmug::error::none; }
		explicit operator bool() const noexcept { return has_value(); }
		libmug::error error() const noexcept { return _error; }

		T& value() & noexcept { return _value; }
		const T& value() const& noexcept { return _value; }
		T&& value() && noexcept { return std::move(_value); }

		T& operator*() & noexcept { return _value; }
		const T& operator*() const& noexcept { return _value; }
		T&& operator*() && noexcept { return std::move(_value); }
		T* operator->() noexcept { return &_value; }
		const T* operator->() const noexcept { return &_value; }

	private:
		T _value{};
		libmug::error _error = libmug::error::none;
	};

	// What a call that only acts answers: success, or why it failed.
	template <> class [[nodiscard]] result<void>
	{
	public:
		result() noexcept = default;
		result(const libmug::error e) noexcept : _error(e) {}

		bool has_value() const noexcept { return _error == libmug::error::none; }
		explicit operator bool() const noexcept { return has_value(); }
		libmug::error error() const noexcept { return _error; }

	private:
		libmug::error _error = libmug::error::none;
	};
}
