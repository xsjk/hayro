use crate::font::{Glyph, GlyphRun, PositionedGlyph};
use crate::hayro_cmap::WritingMode;
use crate::{
    BlendMode, ClipPath, Context, Device, DrawMode, DrawProps, FillRule, Image, ImageDrawProps,
    InterpreterCache, InterpreterSettings, Paint, RectExt, SoftMask, interpret_page,
};
use hayro_syntax::page::Page;
use kurbo::{Affine, BezPath, Rect, Shape};

/// Recorded drawing operations in PDF page coordinates.
pub struct DisplayList<'a> {
    commands: Vec<Command<'a>>,
    payload_bytes: usize,
}

impl<'a> DisplayList<'a> {
    /// Interpret a page once, returning a list only if it fits the budget and can be replayed.
    pub fn record(
        page: &'a Page<'a>,
        cache: &InterpreterCache<'a>,
        settings: &InterpreterSettings,
        limit: usize,
    ) -> Option<Self> {
        let mut context = Context::new(
            Affine::IDENTITY,
            page.intersected_crop_box().to_kurbo(),
            cache,
            page.xref(),
            settings.clone(),
        );
        let mut recorder = Recorder {
            list: Some(Self {
                commands: Vec::new(),
                payload_bytes: 0,
            }),
            limit,
        };
        interpret_page(page, &mut context, &mut recorder);
        recorder.list
    }

    /// Report the storage used by commands and their owned payloads.
    pub fn storage_bytes(&self) -> usize {
        self.commands.capacity() * size_of::<Command<'_>>() + self.payload_bytes
    }

    /// Replay the list using a page-to-target transform.
    pub fn replay(&self, device: &mut impl Device<'a>, transform: Affine, target: Rect) {
        let fill_target = target.inflate(1.0, 1.0);
        let [a, b, c, d, _, _] = transform.as_coeffs();
        let axis_aligned = (b == 0.0 && c == 0.0) || (a == 0.0 && d == 0.0);
        let draw_props = |props: &DrawProps<'a>| DrawProps {
            transform: transform * props.transform,
            ..props.clone()
        };

        for command in &self.commands {
            match command {
                Command::Fill(path, bounds, props, fill) => {
                    let props = draw_props(props);
                    if props
                        .transform
                        .transform_rect_bbox(*bounds)
                        .overlaps(fill_target)
                    {
                        device.draw_fill(path, *bounds, props, *fill);
                    }
                }
                Command::Path(path, props, mode) => {
                    device.draw_path(path, draw_props(props), mode);
                }
                Command::Rect(rect, props, mode) => {
                    device.draw_rect(rect, draw_props(props), mode);
                }
                Command::Glyphs(glyphs, writing_mode, props, mode) => {
                    let run = GlyphRun {
                        glyphs,
                        writing_mode: *writing_mode,
                    };
                    device.draw_glyph_run(&run, draw_props(props), mode);
                }
                Command::Image(image, props) => {
                    device.draw_referenced_image(
                        image.clone(),
                        ImageDrawProps {
                            transform: transform * props.transform,
                            ..props.clone()
                        },
                    );
                }
                Command::Clip(clip) => device.push_clip_path(&ClipPath {
                    path: transform * clip.path.clone(),
                    fill: clip.fill,
                }),
                Command::ClipRect(rect) if axis_aligned => {
                    device.push_clip_rect(&transform.transform_rect_bbox(*rect));
                }
                Command::ClipRect(rect) => device.push_clip_path(&ClipPath {
                    path: transform * rect.to_path(0.1),
                    fill: FillRule::NonZero,
                }),
                Command::Group(opacity, mode, isolated, knockout) => {
                    device.push_transparency_group(*opacity, None, *mode, *isolated, *knockout);
                }
                Command::PopClip => device.pop_clip(),
                Command::PopGroup => device.pop_transparency_group(),
            }
        }
    }
}

enum Command<'a> {
    Fill(BezPath, Rect, DrawProps<'a>, FillRule),
    Path(BezPath, DrawProps<'a>, DrawMode),
    Rect(Rect, DrawProps<'a>, DrawMode),
    Glyphs(
        Box<[PositionedGlyph<'a>]>,
        WritingMode,
        DrawProps<'a>,
        DrawMode,
    ),
    Image(Image<'a, 'a>, ImageDrawProps<'a>),
    Clip(ClipPath),
    ClipRect(Rect),
    Group(f32, BlendMode, bool, bool),
    PopClip,
    PopGroup,
}

struct Recorder<'a> {
    list: Option<DisplayList<'a>>,
    limit: usize,
}

impl<'a> Recorder<'a> {
    fn push(&mut self, payload: usize, command: impl FnOnce() -> Command<'a>) {
        let Some(list) = &mut self.list else {
            return;
        };
        let size = size_of::<Command<'a>>();
        let available = self
            .limit
            .saturating_sub(list.payload_bytes.saturating_add(payload))
            / size;
        let capacity = list.commands.capacity();
        if list.commands.len() >= available || capacity > available {
            self.list = None;
            return;
        }
        if list.commands.len() == capacity {
            let next = capacity.saturating_mul(2).max(4).min(available);
            list.commands.reserve_exact(next - list.commands.len());
        }
        list.payload_bytes += payload;
        list.commands.push(command());
    }

    fn paint_bytes(&mut self, paint: &Paint<'_>, mask: &Option<SoftMask<'_>>) -> usize {
        if mask.is_none()
            && let Paint::Color(color) = paint
        {
            size_of_val(color.components())
        } else {
            // Patterns and soft masks can contain geometry tied to the render target.
            self.list = None;
            0
        }
    }
}

impl<'a> Device<'a> for Recorder<'a> {
    fn wants_more_operations(&self) -> bool {
        self.list.is_some()
    }

    fn draw_fill(&mut self, path: &BezPath, bounds: Rect, props: DrawProps<'a>, fill: FillRule) {
        let paint = self.paint_bytes(&props.paint, &props.soft_mask);
        self.push(size_of_val(path.elements()) + paint, || {
            Command::Fill(path.clone(), bounds, props, fill)
        });
    }

    fn draw_path(&mut self, path: &BezPath, props: DrawProps<'a>, mode: &DrawMode) {
        let paint = self.paint_bytes(&props.paint, &props.soft_mask);
        self.push(
            size_of_val(path.elements()) + paint + dash_bytes(mode),
            || Command::Path(path.clone(), props, mode.clone()),
        );
    }

    fn draw_rect(&mut self, rect: &Rect, props: DrawProps<'a>, mode: &DrawMode) {
        let paint = self.paint_bytes(&props.paint, &props.soft_mask);
        self.push(paint + dash_bytes(mode), || {
            Command::Rect(*rect, props, mode.clone())
        });
    }

    fn draw_glyph_run(&mut self, run: &GlyphRun<'_, 'a>, props: DrawProps<'a>, mode: &DrawMode) {
        if matches!(mode, DrawMode::Invisible) {
            return;
        }
        if run
            .glyphs()
            .iter()
            .any(|glyph| matches!(**glyph, Glyph::Type3(_)))
        {
            self.list = None;
            return;
        }
        let paint = self.paint_bytes(&props.paint, &props.soft_mask);
        self.push(size_of_val(run.glyphs()) + paint + dash_bytes(mode), || {
            Command::Glyphs(
                Box::from(run.glyphs()),
                run.writing_mode(),
                props,
                mode.clone(),
            )
        });
    }

    fn draw_image(&mut self, _: Image<'a, '_>, _: ImageDrawProps<'a>) {
        // Inline images can borrow a form's temporary decoded stream.
        self.list = None;
    }

    fn draw_referenced_image(&mut self, image: Image<'a, 'a>, props: ImageDrawProps<'a>) {
        if props.soft_mask.is_some() {
            self.list = None;
            return;
        }
        let paint = match &image {
            Image::Stencil(stencil) => self.paint_bytes(&stencil.paint, &props.soft_mask),
            Image::Raster(_) => 0,
        };
        self.push(paint, || Command::Image(image, props));
    }

    fn push_clip_path(&mut self, clip: &ClipPath) {
        self.push(size_of_val(clip.path.elements()), || {
            Command::Clip(clip.clone())
        });
    }

    fn push_clip_rect(&mut self, rect: &Rect) {
        self.push(0, || Command::ClipRect(*rect));
    }

    fn pop_clip(&mut self) {
        self.push(0, || Command::PopClip);
    }

    fn push_transparency_group(
        &mut self,
        opacity: f32,
        mask: Option<SoftMask<'a>>,
        mode: BlendMode,
        isolated: bool,
        knockout: bool,
    ) {
        if mask.is_some() {
            self.list = None;
            return;
        }
        self.push(0, || Command::Group(opacity, mode, isolated, knockout));
    }

    fn pop_transparency_group(&mut self) {
        self.push(0, || Command::PopGroup);
    }
}

fn dash_bytes(mode: &DrawMode) -> usize {
    match mode {
        DrawMode::Stroke(stroke) | DrawMode::FillAndStroke(_, stroke) => {
            size_of_val(stroke.dash_array.as_slice())
        }
        _ => 0,
    }
}
