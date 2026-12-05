use crate::context::path_as_rect;
use crate::font::GlyphRun;
use crate::util::{Float32Ext, x_y_advances};
use crate::x_object::soft_mask::SoftMask;
use crate::{BlendMode, ClipPath, FillRule, Image, StrokeProps};
use crate::{DrawMode, DrawProps, ImageDrawProps};
use hayro_syntax::object::Dict;
use kurbo::{BezPath, Cap, Join, Rect, Shape};

/// A trait for a device that can be used to process PDF drawing instructions.
pub trait Device<'a> {
    /// Draw a path.
    fn draw_path(&mut self, path: &BezPath, props: DrawProps<'a>, draw_mode: &DrawMode);
    /// Draw a fill, widening degenerate paths to one device pixel.
    #[doc(hidden)]
    fn draw_fill(&mut self, path: &BezPath, bounds: Rect, props: DrawProps<'a>, fill: FillRule) {
        let (x_advance, y_advance) = x_y_advances(&props.transform);
        if !((bounds.width() * x_advance.length()) as f32).is_nearly_zero()
            && !((bounds.height() * y_advance.length()) as f32).is_nearly_zero()
        {
            if let Some(rect) = path_as_rect(path) {
                self.draw_rect(&rect, props, &DrawMode::Fill(fill));
            } else {
                self.draw_path(path, props, &DrawMode::Fill(fill));
            }
        } else {
            let mut line = BezPath::new();
            line.move_to((bounds.x0, bounds.y0));
            line.line_to((bounds.x1, bounds.y1));

            let scale = x_advance.length().max(y_advance.length()) as f32;
            let stroke = StrokeProps {
                line_width: if scale > 0.0 { 1.0 / scale } else { 0.001 },
                line_join: Join::Bevel,
                line_cap: Cap::Butt,
                ..Default::default()
            };
            self.draw_path(&line, props, &DrawMode::Stroke(stroke));
        }
    }
    /// Push a new clip path to the clip stack.
    fn push_clip_path(&mut self, clip_path: &ClipPath);
    /// Push a rectangular clip to the clip stack.
    fn push_clip_rect(&mut self, rect: &Rect) {
        self.push_clip_path(&ClipPath {
            path: rect.to_path(0.1),
            fill: FillRule::NonZero,
        });
    }
    /// Push a new transparency group to the blend stack.
    fn push_transparency_group(
        &mut self,
        opacity: f32,
        mask: Option<SoftMask<'a>>,
        blend_mode: BlendMode,
        isolated: bool,
        knockout: bool,
    );
    /// Draw a run of positioned glyphs.
    fn draw_glyph_run(
        &mut self,
        glyph_run: &GlyphRun<'_, 'a>,
        props: DrawProps<'a>,
        draw_mode: &DrawMode,
    );
    /// Draw an image.
    fn draw_image(&mut self, image: Image<'a, '_>, props: ImageDrawProps<'a>);
    /// Draw an image backed by the PDF rather than by the current content stream.
    #[doc(hidden)]
    fn draw_referenced_image(&mut self, image: Image<'a, 'a>, props: ImageDrawProps<'a>) {
        self.draw_image(image, props);
    }
    /// Whether to keep interpreting the current stream.
    #[doc(hidden)]
    fn wants_more_operations(&self) -> bool {
        true
    }
    /// Whether XObjects may be culled using the interpreter's clip bounds.
    fn can_cull_xobjects(&self) -> bool {
        false
    }
    /// Pop the last clip path or clip rectangle from the clip stack.
    fn pop_clip(&mut self);
    /// Pop the last transparency group from the blend stack.
    fn pop_transparency_group(&mut self);
    /// Draw a rectangle directly, without going through the general path pipeline.
    fn draw_rect(&mut self, rect: &Rect, props: DrawProps<'a>, draw_mode: &DrawMode) {
        self.draw_path(&rect.to_path(0.1), props, draw_mode);
    }
    /// Called at the start of a marked-content sequence with its tag and property list.
    fn begin_marked_content(&mut self, _tag: &[u8], _properties: Option<&Dict<'_>>) {}
    /// Called at the end of a marked content sequence (EMC).
    fn end_marked_content(&mut self) {}
}

/// A device that discards all drawing operations.
pub struct DummyDevice;

impl Device<'_> for DummyDevice {
    fn draw_path(&mut self, _: &BezPath, _: DrawProps<'_>, _: &DrawMode) {}
    fn push_clip_path(&mut self, _: &ClipPath) {}
    fn push_transparency_group(
        &mut self,
        _: f32,
        _: Option<SoftMask<'_>>,
        _: BlendMode,
        _: bool,
        _: bool,
    ) {
    }
    fn draw_glyph_run(&mut self, _: &GlyphRun<'_, '_>, _: DrawProps<'_>, _: &DrawMode) {}
    fn draw_image(&mut self, _: Image<'_, '_>, _: ImageDrawProps<'_>) {}
    fn pop_clip(&mut self) {}
    fn pop_transparency_group(&mut self) {}
}
