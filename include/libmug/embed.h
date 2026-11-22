// This file is part of libmug.
// Copyright 2026  Zac Walker
// SPDX-License-Identifier: MIT

// Purpose: Recognising faces - the crop SFace was trained on, aligned on a face's landmarks by detect.h's
// template_fit and sampled from the picture as OpenCV's FaceRecognizerSF samples it, and the vector SFace makes of it,
// run on libmug's own kernels - and the model id a vector carries. Built unless LIBMUG_RECOGNITION is off.

#pragma once

#include "libmug/detect.h"
#include "libmug/image.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

namespace libmug
{
	constexpr int vector_size = 128;
	constexpr std::size_t crop_bytes = std::size_t{crop_extent} * crop_extent * 3;

	// What SFace makes of a face: 128 values, normalised, so the cosine between two faces is their dot product.
	using face_vector = std::array<float, vector_size>;

	// The crop SFace reads: 112 by 112 pixels of red, green and blue from 0 to 255, sampled bilinearly through
	// `to_crop`, which carries the view's stored pixels onto the crop's, pixel centres at whole coordinates and black
	// past the picture's edge, as FaceRecognizerSF samples it. A packed or an NV12 picture's colour, a gray one's
	// luma in all three. False where more than `max_outside` of the crop lies past the picture.
	bool sample_crop(const image_view& image, const affine& to_crop, double max_outside,
	                 std::span<std::uint8_t, crop_bytes> rgb);

	// The network. One holds the buffers its calls reuse, so it serves one thread at a time; every embedder shares
	// the weights, read once, on the first embedder made, and never changed.
	class face_embedder
	{
	public:
		face_embedder();
		~face_embedder();

		face_embedder(const face_embedder&) = delete;
		face_embedder& operator=(const face_embedder&) = delete;
		face_embedder(face_embedder&&) noexcept;
		face_embedder& operator=(face_embedder&&) noexcept;

		// The weights were read: false only for a build whose compiled-in network is damaged.
		bool ready() const noexcept;

		// The vector of a crop sample_crop made. False where the network gives nothing finite.
		bool embed(std::span<const std::uint8_t, crop_bytes> rgb, face_vector& result);

		// The vector of the face whose upright landmarks are `marks`, in the picture the view holds: fitted to the
		// template, sampled, then embedded. False where the landmarks fit nothing, the crop lies past the picture
		// by more than `max_outside`, or the network gives nothing finite.
		bool embed(const image_view& image, const landmarks& marks, double max_outside, face_vector& result);

		struct state;

	private:
		std::unique_ptr<state> _state;
	};

	// One number for everything a vector depends on: the detector's weights and how its input is made, the template,
	// the sampling, and the recognition network's weights. Two vectors are comparable when they carry the same one.
	// Never zero.
	std::uint32_t model_id() noexcept;
}
