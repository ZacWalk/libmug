// This file is part of libmug.
// Copyright 2026  Zac Walker
// SPDX-License-Identifier: MIT

// Purpose: The memory the kernels read and write - arrays aligned for the widest vector libmug dispatches to, which
// grow and are written over rather than cleared, so a detector or embedder reading one picture after another
// allocates nothing once it has read the largest.

#pragma once

#include <algorithm>
#include <cstddef>
#include <memory>
#include <new>
#include <type_traits>

namespace libmug::detail
{
	constexpr std::size_t alignment = 64;

	struct aligned_delete
	{
		void operator()(void* p) const noexcept { ::operator delete[](p, std::align_val_t{alignment}); }
	};

	// An array of a trivial type, its contents undefined after it grows.
	template <typename T> class buffer
	{
		static_assert(std::is_trivially_copyable_v<T> && std::is_trivially_default_constructible_v<T>);

	public:
		buffer() = default;
		explicit buffer(const std::size_t count) { resize(count); }

		void resize(const std::size_t count)
		{
			if (count > _capacity)
			{
				_data.reset(static_cast<T*>(::operator new[](count * sizeof(T), std::align_val_t{alignment})));
				_capacity = count;
			}

			_size = count;
		}

		void fill(const T value) noexcept { std::fill_n(_data.get(), _size, value); }

		T* data() noexcept { return _data.get(); }
		const T* data() const noexcept { return _data.get(); }
		std::size_t size() const noexcept { return _size; }
		bool empty() const noexcept { return _size == 0; }

		T& operator[](const std::size_t i) noexcept { return _data.get()[i]; }
		const T& operator[](const std::size_t i) const noexcept { return _data.get()[i]; }

	private:
		std::unique_ptr<T[], aligned_delete> _data;
		std::size_t _size = 0;
		std::size_t _capacity = 0;
	};
}
