use crate::Renderer;
use fearless_simd::{Level, Select, Simd, SimdBase, SimdInto, mask8x32, u8x32, u16x16};
use hayro_interpret::util::x_y_advances;
use hayro_interpret::{FillRule, ImageData, ImageDrawProps, LumaData, Paint, RgbData};
use kurbo::{Affine, Rect};
use pic_scale::{
    ImageSize, ImageStore, ImageStoreMut, PicScaleError, Resampling, ResamplingFunction, Scaler,
};
use rustc_hash::FxHashMap;
use std::borrow::Cow;
use std::collections::VecDeque;
use std::rc::Rc;
use std::sync::Arc;
use vello_cpu::peniko::{Compose, Fill, ImageQuality, ImageSampler, Mix};
use vello_cpu::{Image, ImageSource, Mask, PixelMetadata, Pixmap, peniko};

// Hermite has no negative weights, so resampled premultiplied color never exceeds alpha.
pub(super) const RESAMPLING_FUNCTION: ResamplingFunction = ResamplingFunction::Hermite;

#[derive(Clone, Copy, Hash, PartialEq, Eq)]
struct ImageKey {
    source: u128,
    x_scale: u64,
    y_scale: u64,
    force_interpolation: bool,
}

#[derive(Clone)]
struct PreparedImage {
    pixmap: Arc<Pixmap>,
    quality: ImageQuality,
    decode_scale: Affine,
    resize_scale: Affine,
}

impl PreparedImage {
    fn bytes(&self) -> u64 {
        u64::from(self.pixmap.width()) * u64::from(self.pixmap.height()) * 4
    }
}

const IMAGE_CACHE_BYTES: usize = 64 * 1024 * 1024;
const MAX_CACHED_IMAGES: usize = 256;

struct RasterSamples {
    image: ImageData,
    alpha: Option<LumaData>,
    premultiplied: bool,
}

impl RasterSamples {
    fn premultiply(&mut self, level: Level) {
        let Some(alpha) = &self.alpha else {
            return;
        };
        self.premultiplied = match &mut self.image {
            ImageData::Rgb(rgb)
                if (rgb.width, rgb.height, rgb.interpolate)
                    == (alpha.width, alpha.height, alpha.interpolate) =>
            {
                premultiply_with_alpha::<3>(level, &mut rgb.data, &alpha.data);
                true
            }
            ImageData::Luma(luma)
                if (luma.width, luma.height, luma.interpolate)
                    == (alpha.width, alpha.height, alpha.interpolate) =>
            {
                premultiply_with_alpha::<1>(level, &mut luma.data, &alpha.data);
                true
            }
            _ => false,
        };
    }
}

struct CachedSamples {
    data: Rc<RasterSamples>,
    bytes: usize,
    last_render: u64,
}

#[derive(Default)]
pub(crate) struct ImageCache {
    decoded: FxHashMap<u128, CachedSamples>,
    decoded_bytes: usize,
    prepared: VecDeque<(ImageKey, PreparedImage)>,
    prepared_bytes: usize,
    render: u64,
}

impl ImageCache {
    pub(crate) fn begin_render(&mut self) {
        self.render = self.render.saturating_add(1);
    }

    fn prepared(&mut self, key: ImageKey) -> Option<PreparedImage> {
        let index = self.prepared.iter().position(|(id, _)| *id == key)?;
        let entry = self.prepared.remove(index).unwrap();
        let image = entry.1.clone();
        self.prepared.push_back(entry);
        Some(image)
    }

    fn insert_prepared(&mut self, key: ImageKey, image: PreparedImage) {
        let budget = IMAGE_CACHE_BYTES - self.decoded_bytes;
        if image.bytes() > budget as u64 {
            return;
        }
        let bytes = image.bytes() as usize;
        self.trim_prepared(budget - bytes);
        self.prepared.push_back((key, image));
        self.prepared_bytes += bytes;
    }

    fn trim_prepared(&mut self, limit: usize) {
        while self.prepared_bytes > limit || self.prepared.len() >= MAX_CACHED_IMAGES {
            let (_, image) = self.prepared.pop_front().unwrap();
            self.prepared_bytes -= image.bytes() as usize;
        }
    }

    fn decoded(&mut self, key: u128) -> Option<Rc<RasterSamples>> {
        let entry = self.decoded.get_mut(&key)?;
        entry.last_render = self.render;
        Some(entry.data.clone())
    }

    fn insert_decoded(
        &mut self,
        key: u128,
        mut samples: RasterSamples,
        level: Level,
    ) -> Rc<RasterSamples> {
        let color = match &mut samples.image {
            ImageData::Rgb(rgb) => &mut rgb.data,
            ImageData::Luma(luma) => &mut luma.data,
        };
        let bytes = color.len() + samples.alpha.as_ref().map_or(0, |alpha| alpha.data.len());
        if bytes > IMAGE_CACHE_BYTES {
            return Rc::new(samples);
        }

        if bytes > IMAGE_CACHE_BYTES - self.decoded_bytes || self.decoded.len() >= MAX_CACHED_IMAGES
        {
            // Protect the previous render's working set from cyclic eviction.
            self.decoded.retain(|_, entry| {
                let keep = entry.last_render >= self.render.saturating_sub(1);
                if !keep {
                    self.decoded_bytes -= entry.bytes;
                }
                keep
            });
        }
        if bytes > IMAGE_CACHE_BYTES - self.decoded_bytes || self.decoded.len() >= MAX_CACHED_IMAGES
        {
            return Rc::new(samples);
        }

        color.shrink_to_fit();
        let mut bytes = color.capacity();
        if let Some(alpha) = samples.alpha.as_mut() {
            alpha.data.shrink_to_fit();
            bytes += alpha.data.capacity();
        }

        if bytes <= IMAGE_CACHE_BYTES - self.decoded_bytes {
            self.trim_prepared(IMAGE_CACHE_BYTES - self.decoded_bytes - bytes);
            samples.premultiply(level);
            let data = Rc::new(samples);
            self.decoded.insert(
                key,
                CachedSamples {
                    data: data.clone(),
                    bytes,
                    last_render: self.render,
                },
            );
            self.decoded_bytes += bytes;
            return data;
        }
        Rc::new(samples)
    }
}

#[derive(Clone, Copy)]
enum ImagePixelFormat {
    Luma,
    Rgb,
    PremultipliedRgba,
}

struct SolidColorImage {
    color: [u8; 3],
    width: u32,
    height: u32,
    interpolate: bool,
}

enum RenderImageData<'a> {
    Rgb(&'a RgbData),
    Luma(&'a LumaData),
    Solid(SolidColorImage),
}

impl<'a> From<&'a ImageData> for RenderImageData<'a> {
    fn from(value: &'a ImageData) -> Self {
        match value {
            ImageData::Rgb(rgb) => Self::Rgb(rgb),
            ImageData::Luma(luma) => Self::Luma(luma),
        }
    }
}

impl RenderImageData<'_> {
    fn width(&self) -> u32 {
        match self {
            Self::Rgb(d) => d.width,
            Self::Luma(d) => d.width,
            Self::Solid(d) => d.width,
        }
    }

    fn height(&self) -> u32 {
        match self {
            Self::Rgb(d) => d.height,
            Self::Luma(d) => d.height,
            Self::Solid(d) => d.height,
        }
    }

    fn interpolate(&self) -> bool {
        match self {
            Self::Rgb(d) => d.interpolate,
            Self::Luma(d) => d.interpolate,
            Self::Solid(d) => d.interpolate,
        }
    }
}

impl Renderer<'_> {
    fn draw_image_with_alpha_mask(
        &mut self,
        image_data: RenderImageData<'_>,
        alpha_data: &LumaData,
    ) {
        let img_width = image_data.width();
        let img_height = image_data.height();
        let image_transform = *self.ctx.transform();
        let mask_transform = image_transform
            * Affine::scale_non_uniform(
                img_width as f64 / alpha_data.width as f64,
                img_height as f64 / alpha_data.height as f64,
            );
        let mask_image = SolidColorImage {
            color: [0; 3],
            width: alpha_data.width,
            height: alpha_data.height,
            interpolate: alpha_data.interpolate,
        };

        self.ctx.push_layer(None, None, None, None, None);
        self.ctx.set_transform(image_transform);
        self.draw_image(image_data, None);

        self.ctx.push_layer(
            None,
            Some(peniko::BlendMode::new(Mix::Normal, Compose::DestIn)),
            None,
            None,
            None,
        );
        self.ctx.set_transform(mask_transform);
        // No recursion: the solid image's size and interpolation always match `alpha_data`.
        self.draw_image(RenderImageData::Solid(mask_image), Some(alpha_data));
        self.ctx.pop_layer();
        self.ctx.pop_layer();
        self.ctx.set_transform(image_transform);
    }

    fn draw_image(&mut self, image_data: RenderImageData<'_>, alpha_data: Option<&LumaData>) {
        self.draw_image_cached(image_data, alpha_data, false, None);
    }

    fn draw_image_cached(
        &mut self,
        image_data: RenderImageData<'_>,
        alpha_data: Option<&LumaData>,
        premultiplied: bool,
        cache: Option<(ImageKey, Affine)>,
    ) {
        let cur_transform = *self.ctx.transform();
        let mut additional_transform = Affine::IDENTITY;

        let (x_scale, y_scale) = {
            let (x, y) = x_y_advances(&cur_transform);
            (x.length() as f32, y.length() as f32)
        };
        let mut img_width = image_data.width();
        let mut img_height = image_data.height();
        let interpolate = image_data.interpolate() || self.global.force_image_interpolation;

        if let Some(a) = &alpha_data
            && (a.width != img_width
                || a.height != img_height
                || (a.interpolate || self.global.force_image_interpolation) != interpolate)
        {
            return self.draw_image_with_alpha_mask(image_data, alpha_data.unwrap());
        }

        let mut quality = if interpolate {
            ImageQuality::Medium
        } else {
            ImageQuality::Low
        };

        let has_alpha = alpha_data.is_some();
        let mut may_have_transparency = has_alpha;
        let needs_resize = x_scale < 1.0 || y_scale < 1.0;
        if !needs_resize
            && !interpolate
            && (!has_alpha || premultiplied)
            && cache.is_some()
            && let RenderImageData::Rgb(rgb) = &image_data
            && u64::from(img_width) * u64::from(img_height) * 4
                > (IMAGE_CACHE_BYTES - self.global.images.borrow().decoded_bytes) as u64
            && self.draw_visible_rgb(rgb, alpha_data, cur_transform)
        {
            return;
        }
        let (new_width, new_height) = if needs_resize {
            let w = (img_width as f32 * x_scale)
                .ceil()
                .max(1.0)
                .min((u16::MAX / 2) as f32) as u32;
            let h = (img_height as f32 * y_scale)
                .ceil()
                .max(1.0)
                .min((u16::MAX / 2) as f32) as u32;
            if self.in_type3_glyph {
                quality = ImageQuality::High;
            }
            (w, h)
        } else {
            (img_width, img_height)
        };

        let mut needs_premultiplication = has_alpha && !premultiplied;
        let mut rgba_data = if matches!(&image_data, RenderImageData::Solid(_)) && has_alpha {
            let RenderImageData::Solid(solid) = image_data else {
                unreachable!()
            };
            let alpha = alpha_data.unwrap();

            let resized;
            let alpha_data = if !needs_resize {
                &alpha.data
            } else {
                resized = resize_image_data(
                    &self.global.scaler,
                    &alpha.data,
                    img_width,
                    img_height,
                    new_width,
                    new_height,
                    ImagePixelFormat::Luma,
                );
                additional_transform = Affine::scale_non_uniform(
                    img_width as f64 / new_width as f64,
                    img_height as f64 / new_height as f64,
                );
                img_width = new_width;
                img_height = new_height;
                &resized
            };

            let [r, g, b] = solid.color;
            alpha_data
                .iter()
                .flat_map(|a| [r, g, b, *a])
                .collect::<Vec<_>>()
        } else if matches!(&image_data, RenderImageData::Luma(_)) && !has_alpha {
            let RenderImageData::Luma(luma) = image_data else {
                unreachable!()
            };

            let resized;
            let luma_data = if !needs_resize {
                &luma.data
            } else {
                resized = resize_image_data(
                    &self.global.scaler,
                    &luma.data,
                    img_width,
                    img_height,
                    new_width,
                    new_height,
                    ImagePixelFormat::Luma,
                );
                additional_transform = Affine::scale_non_uniform(
                    img_width as f64 / new_width as f64,
                    img_height as f64 / new_height as f64,
                );
                img_width = new_width;
                img_height = new_height;
                &resized
            };

            let mut out = vec![0; luma_data.len() * 4];
            for (out, g) in out.as_chunks_mut::<4>().0.iter_mut().zip(luma_data) {
                *out = [*g, *g, *g, 255];
            }
            out
        } else if matches!(&image_data, RenderImageData::Luma(_)) && has_alpha {
            let RenderImageData::Luma(luma) = image_data else {
                unreachable!()
            };
            let alpha = alpha_data.unwrap();

            if !needs_resize {
                luma.data
                    .iter()
                    .zip(&alpha.data)
                    .flat_map(|(g, a)| [*g, *g, *g, *a])
                    .collect::<Vec<_>>()
            } else {
                let resized = downscale_with_alpha::<1>(
                    self.global.level,
                    &self.global.scaler,
                    &luma.data,
                    &alpha.data,
                    premultiplied,
                    img_width,
                    img_height,
                    new_width,
                    new_height,
                );
                additional_transform = Affine::scale_non_uniform(
                    img_width as f64 / new_width as f64,
                    img_height as f64 / new_height as f64,
                );
                img_width = new_width;
                img_height = new_height;
                needs_premultiplication = false;
                resized
            }
        } else if matches!(&image_data, RenderImageData::Rgb(_)) && needs_resize {
            let RenderImageData::Rgb(rgb) = image_data else {
                unreachable!()
            };

            let resized = if let Some(alpha) = alpha_data {
                needs_premultiplication = false;
                downscale_with_alpha::<3>(
                    self.global.level,
                    &self.global.scaler,
                    &rgb.data,
                    &alpha.data,
                    premultiplied,
                    img_width,
                    img_height,
                    new_width,
                    new_height,
                )
            } else {
                let resized = resize_image_data(
                    &self.global.scaler,
                    &rgb.data,
                    img_width,
                    img_height,
                    new_width,
                    new_height,
                    ImagePixelFormat::Rgb,
                );
                resized
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .flat_map(|rgb| [rgb[0], rgb[1], rgb[2], 255])
                    .collect::<Vec<_>>()
            };
            additional_transform = Affine::scale_non_uniform(
                img_width as f64 / new_width as f64,
                img_height as f64 / new_height as f64,
            );
            img_width = new_width;
            img_height = new_height;
            resized
        } else {
            let rgb_data = match image_data {
                RenderImageData::Rgb(rgb) => Cow::Borrowed(rgb.data.as_slice()),
                RenderImageData::Luma(luma) => {
                    let mut rgb = vec![0; luma.data.len() * 3];
                    for (rgb, g) in rgb.as_chunks_mut::<3>().0.iter_mut().zip(&luma.data) {
                        *rgb = [*g, *g, *g];
                    }
                    Cow::Owned(rgb)
                }
                RenderImageData::Solid(solid) => Cow::Owned(
                    solid
                        .color
                        .repeat(solid.width as usize * solid.height as usize),
                ),
            };

            let mut rgba_data = match alpha_data.map(|alpha| alpha.data.as_slice()) {
                None => rgb_data
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .flat_map(|rgb| [rgb[0], rgb[1], rgb[2], 255])
                    .collect::<Vec<_>>(),
                Some(alpha) => rgb_data
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .zip(alpha)
                    .flat_map(|(rgb, a)| [rgb[0], rgb[1], rgb[2], *a])
                    .collect::<Vec<_>>(),
            };

            if !needs_resize {
                rgba_data
            } else {
                if needs_premultiplication {
                    premultiply_rgba(self.global.level, &mut rgba_data);
                    needs_premultiplication = false;
                }
                let resized = resize_image_data(
                    &self.global.scaler,
                    &rgba_data,
                    img_width,
                    img_height,
                    new_width,
                    new_height,
                    ImagePixelFormat::PremultipliedRgba,
                );
                additional_transform = Affine::scale_non_uniform(
                    img_width as f64 / new_width as f64,
                    img_height as f64 / new_height as f64,
                );
                img_width = new_width;
                img_height = new_height;
                resized
            }
        };

        if needs_premultiplication {
            premultiply_rgba(self.global.level, &mut rgba_data);
        }

        // Pad Type3 glyph images with transparent pixels so edge sampling doesn't make them look bold.
        if self.in_type3_glyph {
            let mut padded_image = vec![];
            padded_image.extend(vec![0; (4 * img_width as usize + 16) * 2]);

            for row in rgba_data.chunks_exact(img_width as usize * 4) {
                padded_image.extend([0; 8]);
                padded_image.extend(row);
                padded_image.extend([0; 8]);
            }

            padded_image.extend(vec![0; (4 * img_width as usize + 16) * 2]);
            img_width += 4;
            img_height += 4;
            additional_transform *= Affine::translate((-2.0, -2.0));
            may_have_transparency = true;

            rgba_data = padded_image;
        }

        let pixmap = Arc::new(Pixmap::from_parts(
            rgba_data,
            img_width as u16,
            img_height as u16,
            PixelMetadata {
                may_have_transparency,
                ..Default::default()
            },
        ));

        if let Some((key, decode_scale)) = cache {
            self.global.images.borrow_mut().insert_prepared(
                key,
                PreparedImage {
                    pixmap: pixmap.clone(),
                    quality,
                    decode_scale,
                    resize_scale: additional_transform,
                },
            );
        }

        self.draw_pixmap(pixmap, quality, cur_transform * additional_transform);
    }

    fn draw_visible_rgb(
        &mut self,
        rgb: &RgbData,
        alpha: Option<&LumaData>,
        transform: Affine,
    ) -> bool {
        let [a, b, c, d, _, _] = transform.as_coeffs();
        if !((b == 0.0 && c == 0.0) || (a == 0.0 && d == 0.0)) {
            return false;
        }
        let target = Rect::new(
            0.0,
            0.0,
            f64::from(self.ctx.width()),
            f64::from(self.ctx.height()),
        );
        let visible = transform.inverse().transform_rect_bbox(target);
        if !visible.is_finite() {
            return false;
        }
        let source = Rect::new(0.0, 0.0, f64::from(rgb.width), f64::from(rgb.height));
        let crop = visible.inflate(2.0, 2.0).expand().intersect(source);
        if crop.area() <= 0.0
            || crop.area() >= source.area() / 2.0
            || crop.x1 > f64::from(u16::MAX)
            || crop.y1 > f64::from(u16::MAX)
        {
            return false;
        }

        // Keep absolute sample coordinates so nearest-neighbor rounding stays the same.
        let width = crop.x1 as u16;
        let height = crop.y1 as u16;
        let x = crop.x0 as usize;
        let y = crop.y0 as usize;
        let stride = rgb.width as usize;
        let pixels = rgb.data.as_chunks::<3>().0;
        let alpha = alpha.map(|value| value.data.as_slice());
        if stride.checked_mul(rgb.height as usize) != Some(pixels.len())
            || alpha.is_some_and(|samples| samples.len() != pixels.len())
        {
            return false;
        }
        let size = usize::from(width) * usize::from(height);
        let Some(bytes) = size.checked_mul(4) else {
            return false;
        };
        let mut rgba = vec![if alpha.is_some() { 0 } else { 255 }; bytes];
        for (row, dst) in rgba
            .chunks_exact_mut(usize::from(width) * 4)
            .enumerate()
            .skip(y)
        {
            let offset = row * stride;
            let dst = dst.as_chunks_mut::<4>().0;
            for i in x..usize::from(width) {
                let [r, g, b] = pixels[offset + i];
                dst[i] = [r, g, b, alpha.map_or(255, |samples| samples[offset + i])];
            }
        }
        let pixmap = Pixmap::from_parts(
            rgba,
            width,
            height,
            PixelMetadata {
                may_have_transparency: alpha.is_some(),
                ..Default::default()
            },
        );
        self.draw_pixmap(Arc::new(pixmap), ImageQuality::Low, transform);
        true
    }

    fn draw_pixmap(&mut self, pixmap: Arc<Pixmap>, quality: ImageQuality, transform: Affine) {
        let (width, height) = (pixmap.width(), pixmap.height());
        let image = Image {
            image: ImageSource::Pixmap(pixmap),
            sampler: ImageSampler {
                x_extend: peniko::Extend::Pad,
                y_extend: peniko::Extend::Pad,
                quality,
                alpha: 1.0,
            },
        };

        self.ctx.set_transform(transform);
        self.ctx.set_paint(image);
        self.ctx
            .fill_rect(&Rect::new(0.0, 0.0, width as f64, height as f64));
    }

    fn draw_samples(&mut self, samples: &RasterSamples, transform: Affine, key: Option<ImageKey>) {
        let (sx, sy) = samples.image.scale_factors();
        let decode_scale = Affine::scale_non_uniform(sx as f64, sy as f64);
        self.ctx.set_transform(transform * decode_scale);
        self.draw_image_cached(
            (&samples.image).into(),
            samples.alpha.as_ref(),
            samples.premultiplied,
            key.map(|key| (key, decode_scale)),
        );
    }

    pub(super) fn draw_pdf_image<'a>(
        &mut self,
        image: hayro_interpret::Image<'a, '_>,
        props: ImageDrawProps<'a>,
    ) {
        let local = Rect::new(0.0, 0.0, image.width() as f64, image.height() as f64);
        if self.misses_target(props.transform.transform_rect_bbox(local)) {
            return;
        }

        self.apply_image_props(&props);
        let mut transform = props.transform;
        self.ctx.set_paint_transform(Affine::IDENTITY);
        self.ctx.set_aliasing_threshold(Some(1));

        let (x, y) = x_y_advances(&transform);
        let (x_scale, y_scale) = (x.length(), y.length());
        let target_width = (x_scale * image.width() as f64).ceil() as u32;
        let target_height = (y_scale * image.height() as f64).ceil() as u32;

        match image {
            hayro_interpret::Image::Stencil(s) => {
                s.with_stencil(
                    |stencil, paint| {
                        transform *= Affine::scale_non_uniform(
                            stencil.scale_factors.0 as f64,
                            stencil.scale_factors.1 as f64,
                        );

                        match paint {
                            Paint::Color(c) => {
                                let color = c.to_rgba().to_rgba8();
                                let alpha = color[3];

                                let blend_mode = self.ctx.blend_mode();
                                let push_layer =
                                    alpha != 255 || blend_mode != peniko::BlendMode::default();
                                self.ctx.set_transform(transform);
                                if push_layer {
                                    self.ctx.push_layer(
                                        None,
                                        Some(blend_mode),
                                        Some(alpha as f32 / 255.0),
                                        None,
                                        None,
                                    );
                                }
                                let old_rule = *self.ctx.fill_rule();
                                self.ctx.set_fill_rule(Fill::NonZero);

                                self.draw_image(
                                    RenderImageData::Solid(SolidColorImage {
                                        color: [color[0], color[1], color[2]],
                                        width: stencil.width,
                                        height: stencil.height,
                                        interpolate: stencil.interpolate,
                                    }),
                                    Some(&stencil),
                                );

                                if push_layer {
                                    self.ctx.pop_layer();
                                }

                                self.ctx.set_fill_rule(old_rule);
                            }
                            Paint::Pattern(_) => {
                                let (width, height) = (self.ctx.width(), self.ctx.height());
                                let stencil_rect = Rect::new(
                                    0.0,
                                    0.0,
                                    stencil.width as f64,
                                    stencil.height as f64,
                                );
                                let mask_pix = {
                                    let rgb_bytes = RgbData {
                                        data: vec![
                                            255;
                                            stencil.width as usize
                                                * stencil.height as usize
                                                * 3
                                        ],
                                        width: stencil.width,
                                        height: stencil.height,
                                        interpolate: stencil.interpolate,
                                        scale_factors: stencil.scale_factors,
                                    };
                                    let mut ctx = self.child_context(width, height);
                                    let mut sub_renderer = Renderer::new(&mut ctx, self.global);
                                    let mut sub_pix = Pixmap::new(width, height);
                                    sub_renderer.ctx.set_transform(transform);
                                    sub_renderer.draw_image(
                                        RenderImageData::Rgb(&rgb_bytes),
                                        Some(&stencil),
                                    );
                                    sub_renderer.ctx.flush();
                                    let mut resources = vello_cpu::Resources::default();
                                    sub_renderer.ctx.render(&mut sub_pix, &mut resources);
                                    sub_pix
                                };

                                self.ctx.push_layer(
                                    None,
                                    Some(self.ctx.blend_mode()),
                                    None,
                                    Some(Mask::new_luminance(&mask_pix)),
                                    None,
                                );
                                self.ctx.set_transform(transform);

                                let clip_path = self.set_paint(paint, || stencil_rect, false);
                                if let Some(clip_path) = clip_path.as_ref() {
                                    self.push_clip_path_inner(clip_path, FillRule::NonZero);
                                }
                                self.ctx.fill_rect(&stencil_rect);
                                if clip_path.is_some() {
                                    self.ctx.pop_clip();
                                }

                                self.ctx.pop_layer();
                            }
                        };
                    },
                    Some((target_width, target_height)),
                );
            }
            hayro_interpret::Image::Raster(r) => {
                let key = (!self.in_type3_glyph)
                    .then(|| r.raster_cache_key())
                    .flatten()
                    .map(|source| ImageKey {
                        source,
                        x_scale: x_scale.to_bits(),
                        y_scale: y_scale.to_bits(),
                        force_interpolation: self.global.force_image_interpolation,
                    });
                let cached = key.and_then(|key| self.global.images.borrow_mut().prepared(key));
                if let Some(image) = cached {
                    self.draw_pixmap(
                        image.pixmap,
                        image.quality,
                        (transform * image.decode_scale) * image.resize_scale,
                    );
                } else {
                    let source = key
                        .filter(|_| r.has_fixed_decode_size())
                        .map(|key| key.source);
                    let samples =
                        source.and_then(|key| self.global.images.borrow_mut().decoded(key));
                    if let Some(samples) = samples {
                        self.draw_samples(&samples, transform, key);
                    } else {
                        r.with_rgba(
                            |image, alpha| {
                                let samples = RasterSamples {
                                    image,
                                    alpha,
                                    premultiplied: false,
                                };
                                if let Some(source) = source {
                                    let samples = self.global.images.borrow_mut().insert_decoded(
                                        source,
                                        samples,
                                        self.global.level,
                                    );
                                    self.draw_samples(&samples, transform, key);
                                } else {
                                    self.draw_samples(&samples, transform, key);
                                }
                            },
                            Some((target_width, target_height)),
                        );
                    }
                }
            }
        }

        self.ctx
            .set_aliasing_threshold(self.global.aliasing_threshold);
    }
}

trait Splat4thExt {
    fn splat_4th(self) -> Self;
}

impl<S: Simd> Splat4thExt for u8x32<S> {
    #[inline(always)]
    fn splat_4th(self) -> Self {
        [
            self[3], self[3], self[3], self[3], self[7], self[7], self[7], self[7], self[11],
            self[11], self[11], self[11], self[15], self[15], self[15], self[15], self[19],
            self[19], self[19], self[19], self[23], self[23], self[23], self[23], self[27],
            self[27], self[27], self[27], self[31], self[31], self[31], self[31],
        ]
        .simd_into(self.simd)
    }
}

fn resize_image_data(
    scaler: &Scaler,
    data: &[u8],
    src_width: u32,
    src_height: u32,
    new_width: u32,
    new_height: u32,
    pixel_format: ImagePixelFormat,
) -> Vec<u8> {
    match pixel_format {
        ImagePixelFormat::Luma => resize_image_data_impl::<1>(
            scaler,
            data,
            src_width,
            src_height,
            new_width,
            new_height,
            |scaler, source_size, target_size| {
                scaler.plan_planar_resampling(source_size, target_size)
            },
        ),
        ImagePixelFormat::Rgb => resize_image_data_impl::<3>(
            scaler,
            data,
            src_width,
            src_height,
            new_width,
            new_height,
            |scaler, source_size, target_size| scaler.plan_rgb_resampling(source_size, target_size),
        ),
        ImagePixelFormat::PremultipliedRgba => resize_image_data_impl::<4>(
            scaler,
            data,
            src_width,
            src_height,
            new_width,
            new_height,
            |scaler, source_size, target_size| {
                scaler.plan_rgba_resampling(source_size, target_size, false)
            },
        ),
    }
}

fn resize_image_data_impl<const N: usize>(
    scaler: &Scaler,
    data: &[u8],
    src_width: u32,
    src_height: u32,
    new_width: u32,
    new_height: u32,
    plan: impl FnOnce(&Scaler, ImageSize, ImageSize) -> Result<Arc<Resampling<u8, N>>, PicScaleError>,
) -> Vec<u8> {
    let source_size = ImageSize::new(src_width as usize, src_height as usize);
    let target_size = ImageSize::new(new_width as usize, new_height as usize);
    let src =
        ImageStore::<u8, N>::from_slice(data, src_width as usize, src_height as usize).unwrap();
    let mut out = vec![0; new_width as usize * new_height as usize * N];
    let mut dst =
        ImageStoreMut::<u8, N>::from_slice(&mut out, new_width as usize, new_height as usize)
            .unwrap();
    let plan = plan(scaler, source_size, target_size).unwrap();
    plan.resample(&src, &mut dst).unwrap();
    out
}

fn downscale_with_alpha<const N: usize>(
    level: Level,
    scaler: &Scaler,
    color: &[u8],
    alpha: &[u8],
    premultiplied: bool,
    src_width: u32,
    src_height: u32,
    new_width: u32,
    new_height: u32,
) -> Vec<u8> {
    let scaled;
    let color = if premultiplied {
        color
    } else {
        let mut owned = color.to_vec();
        premultiply_with_alpha::<N>(level, &mut owned, alpha);
        scaled = owned;
        &scaled
    };

    let color_format = if N == 1 {
        ImagePixelFormat::Luma
    } else {
        ImagePixelFormat::Rgb
    };
    let color = resize_image_data(
        scaler,
        color,
        src_width,
        src_height,
        new_width,
        new_height,
        color_format,
    );
    let alpha = resize_image_data(
        scaler,
        alpha,
        src_width,
        src_height,
        new_width,
        new_height,
        ImagePixelFormat::Luma,
    );

    color
        .as_chunks::<N>()
        .0
        .iter()
        .zip(alpha)
        .flat_map(|(pixel, a)| match pixel.as_slice() {
            [g] => [*g, *g, *g, a],
            [r, g, b] => [*r, *g, *b, a],
            _ => unreachable!(),
        })
        .collect()
}

fn premultiply_with_alpha<const N: usize>(level: Level, color: &mut [u8], alpha: &[u8]) {
    let simd_pixels = alpha.len() / 32 * 32;
    let (simd_color, tail_color) = color.split_at_mut(simd_pixels * N);
    let (simd_alpha, tail_alpha) = alpha.split_at(simd_pixels);

    #[inline(always)]
    fn premultiply_luma_simd<S: Simd>(simd: S, luma: &mut [u8], alpha: &[u8]) {
        for (luma, alpha) in luma
            .as_chunks_mut::<32>()
            .0
            .iter_mut()
            .zip(alpha.as_chunks::<32>().0)
        {
            let premultiplied = normalized_mul(
                simd,
                u8x32::from_slice(simd, luma),
                u8x32::from_slice(simd, alpha),
            );
            premultiplied.store_slice(luma);
        }
    }

    #[inline(always)]
    fn premultiply_rgb_simd<S: Simd>(simd: S, rgb: &mut [u8], alpha: &[u8]) {
        const ALPHA_INDICES: [[u8; 16]; 3] = [
            [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5],
            [5, 5, 6, 6, 6, 7, 7, 7, 8, 8, 8, 9, 9, 9, 10, 10],
            [
                10, 11, 11, 11, 12, 12, 12, 13, 13, 13, 14, 14, 14, 15, 15, 15,
            ],
        ];

        let [i0, i1, i2] = ALPHA_INDICES;
        let (i0, i1, i2) = (i0.simd_into(simd), i1.simd_into(simd), i2.simd_into(simd));

        for (rgb, alpha) in rgb
            .as_chunks_mut::<96>()
            .0
            .iter_mut()
            .zip(alpha.as_chunks::<32>().0)
        {
            let (low, high) = simd.split_u8x32(u8x32::from_slice(simd, alpha));
            let alphas = [
                simd.combine_u8x16(
                    simd.swizzle_dyn_u8x16(low, i0),
                    simd.swizzle_dyn_u8x16(low, i1),
                ),
                simd.combine_u8x16(
                    simd.swizzle_dyn_u8x16(low, i2),
                    simd.swizzle_dyn_u8x16(high, i0),
                ),
                simd.combine_u8x16(
                    simd.swizzle_dyn_u8x16(high, i1),
                    simd.swizzle_dyn_u8x16(high, i2),
                ),
            ];

            for (rgb, alpha) in rgb.as_chunks_mut::<32>().0.iter_mut().zip(alphas) {
                normalized_mul(simd, u8x32::from_slice(simd, rgb), alpha).store_slice(rgb);
            }
        }
    }

    if N == 1 {
        fearless_simd::dispatch!(level, simd => premultiply_luma_simd(simd, simd_color, simd_alpha));
    } else {
        fearless_simd::dispatch!(level, simd => premultiply_rgb_simd(simd, simd_color, simd_alpha));
    }

    for (pixel, a) in tail_color.as_chunks_mut::<N>().0.iter_mut().zip(tail_alpha) {
        for c in pixel {
            *c = div_255(u16::from(*c) * u16::from(*a)) as u8;
        }
    }
}

fn premultiply_rgba(level: Level, data: &mut [u8]) {
    let simd_len = data.len() / 32 * 32;
    let (simd_data, tail) = data.split_at_mut(simd_len);

    #[inline(always)]
    fn premultiply_rgba_simd<S: Simd>(simd: S, data: &mut [u8]) {
        let alpha_lanes: mask8x32<S> = [
            0, 0, 0, -1, 0, 0, 0, -1, 0, 0, 0, -1, 0, 0, 0, -1, 0, 0, 0, -1, 0, 0, 0, -1, 0, 0, 0,
            -1, 0, 0, 0, -1,
        ]
        .simd_into(simd);
        for chunk in data.as_chunks_mut::<32>().0 {
            let rgba = u8x32::from_slice(simd, chunk);
            let premultiplied = normalized_mul(simd, rgba, rgba.splat_4th());
            alpha_lanes.select(rgba, premultiplied).store_slice(chunk);
        }
    }

    fearless_simd::dispatch!(level, simd => premultiply_rgba_simd(simd, simd_data));

    for pixel in tail.as_chunks_mut::<4>().0 {
        let alpha = u16::from(pixel[3]);
        pixel[0] = div_255(u16::from(pixel[0]) * alpha) as u8;
        pixel[1] = div_255(u16::from(pixel[1]) * alpha) as u8;
        pixel[2] = div_255(u16::from(pixel[2]) * alpha) as u8;
    }
}

#[inline(always)]
fn normalized_mul<S: Simd>(simd: S, a: u8x32<S>, b: u8x32<S>) -> u8x32<S> {
    let (a_low, a_high) = simd.widen_u8x32(a);
    let (b_low, b_high) = simd.widen_u8x32(b);
    simd.narrow_u16x16((a_low * b_low).div_255(), (a_high * b_high).div_255())
}

trait Div255Ext {
    fn div_255(self) -> Self;
}

impl<S: Simd> Div255Ext for u16x16<S> {
    #[inline(always)]
    fn div_255(self) -> Self {
        (self + Self::splat(self.simd, 255)) >> 8
    }
}

#[inline(always)]
const fn div_255(value: u16) -> u16 {
    (value + 255) >> 8
}
