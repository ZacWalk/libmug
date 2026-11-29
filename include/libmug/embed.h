// This file is part of libmug.
// Copyright 2026  Zac Walker
// SPDX-License-Identifier: MIT

// Purpose: Recognising faces - the crop SFace was trained on, aligned on a face's landmarks by detect.h's
// template_fit and sampled from the picture as OpenCV's FaceRecognizerSF samples it, and the vector SFace makes of it,
// run on libmug's own kernels - and the model id a vector carries. Built unless LIBMUG_RECOGNITION is off, which
// version.h's LIBMUG_HAS_RECOGNITION says.
//
// Threads: an embedder holds the buffers its calls reuse, so it serves one thread at a time; give each thread its
// own. Embedders on different threads run at once: they share SFace's weights, read once - safely, whichever thread
// makes the first embedder - and never changed after.

#pragma once

#include "libmug/detect.h"
#include "libmug/image.h"
#include "libmug/result.h"
#include "libmug/version.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

#if !LIBMUG_HAS_RECOGNITION
#error "libmug/embed.h: this libmug was built with LIBMUG_RECOGNITION off, for detection alone"
#endif

namespace libmug
{
	constexpr int vector_size = 128;
	constexpr std::size_t crop_bytes = std::size_t{crop_extent} * crop_extent * 3;

	// What SFace makes of a face: 128 values, normalised, so the cosine between two faces is their dot product. Two
	// faces of one person score above about 0.363, where SFace's authors place the threshold; vectors are comparable
	// only when they carry the same model_id().
	using face_vector = std::array<float, vector_size>;

	// The crop SFace reads: 112 by 112 pixels of red, green and blue from 0 to 255, sampled bilinearly through
	// `to_crop`, which carries the view's stored pixels onto the crop's, pixel centres at whole coordinates and black
	// past the picture's edge, as FaceRecognizerSF samples it. A packed or an NV12 picture's colour, a gray one's
	// luma in all three. Fails with invalid_view for a view that is not valid(), degenerate for a map that collapses
	// the plane, and outside where more than `max_outside` of the crop lies past the picture - the crop written
	// whole all the same.
	result<void> sample_crop(const image_view& image, const affine& to_crop, double max_outside,
	                         std::span<std::uint8_t, crop_bytes> rgb);

	// The network. Made in any thread; an embedder moved from is as one newly made.
	class face_embedder
	{
	public:
		face_embedder();
		~face_embedder();

		face_embedder(const face_embedder&) = delete;
		face_embedder& operator=(const face_embedder&) = delete;
		face_embedder(face_embedder&&) noexcept;
		face_embedder& operator=(face_embedder&&) noexcept;

		// The weights were read: false only for a build whose compiled-in network is damaged, in which every embed
		// fails with damaged_model.
		bool ready() const noexcept;

		// The vector of a crop sample_crop made. Fails with not_finite where the network gives nothing finite.
		result<face_vector> embed(std::span<const std::uint8_t, crop_bytes> rgb);

		// The vector of the face whose upright landmarks are `marks`, in the picture the view holds: fitted to the
		// template, sampled, then embedded. Fails with invalid_view, with degenerate where the landmarks fit nothing,
		// outside where the crop lies past the picture by more than `max_outside`, and not_finite where the network
		// gives nothing finite.
		result<face_vector> embed(const image_view& image, const landmarks& marks, double max_outside);

		struct state;

	private:
		std::unique_ptr<state> _state;
	};

	// One number for everything a vector depends on: the detector's weights and how its input is made, the template,
	// the sampling, and the recognition network's weights. Two vectors are comparable when they carry the same one.
	// Never zero.
	std::uint32_t model_id() noexcept;
}
