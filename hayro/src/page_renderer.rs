use crate::hayro_syntax::page::Page;
use crate::{RenderCache, RenderSettings, render_into, render_target};
use hayro_interpret::{DisplayList, InterpreterSettings};
use kurbo::Affine;
use std::cell::RefCell;
use std::collections::VecDeque;
use std::rc::Rc;
use vello_cpu::RenderContext;

const MAX_PAGES: usize = 8;
const MAX_BYTES: usize = 16 * 1024 * 1024;

/// A per-document renderer that reuses prepared pages across output sizes.
pub struct PageRenderer<'a> {
    settings: InterpreterSettings,
    resources: RenderCache<'a>,
    pages: RefCell<VecDeque<CachedPage<'a>>>,
}

impl<'a> PageRenderer<'a> {
    /// Create a renderer with fixed interpretation settings for one document.
    pub fn new(settings: InterpreterSettings) -> Self {
        Self {
            settings,
            resources: RenderCache::new(),
            pages: RefCell::default(),
        }
    }

    /// Render a page into the target, reusing its drawing operations when available.
    pub fn render_into(
        &self,
        page: &'a Page<'a>,
        settings: &RenderSettings,
        target: &mut RenderContext,
        transform: Affine,
    ) {
        if let Some(list) = self.prepare(page) {
            render_target(
                page,
                &self.resources,
                settings,
                target,
                transform,
                |device| {
                    list.replay(device, transform);
                },
            );
        } else {
            render_into(
                page,
                &self.resources,
                &self.settings,
                settings,
                target,
                transform,
            );
        }
    }

    fn prepare(&self, page: &'a Page<'a>) -> Option<Rc<DisplayList<'a>>> {
        let mut pages = self.pages.borrow_mut();
        if let Some(index) = pages
            .iter()
            .position(|entry| std::ptr::eq(entry.page, page))
        {
            let entry = pages.remove(index).unwrap();
            let list = entry.list.clone();
            pages.push_front(entry);
            return list;
        }
        drop(pages);

        let list = DisplayList::record(
            page,
            &self.resources.interpreter_cache,
            &self.settings,
            MAX_BYTES,
        )
        .map(Rc::new);
        let entry = CachedPage {
            page,
            list: list.clone(),
        };
        let mut pages = self.pages.borrow_mut();
        let mut bytes = entry.bytes() + pages.iter().map(CachedPage::bytes).sum::<usize>();
        while pages.len() >= MAX_PAGES || bytes > MAX_BYTES {
            bytes -= pages.pop_back().unwrap().bytes();
        }
        pages.push_front(entry);
        list
    }
}

struct CachedPage<'a> {
    page: &'a Page<'a>,
    list: Option<Rc<DisplayList<'a>>>,
}

impl CachedPage<'_> {
    fn bytes(&self) -> usize {
        self.list.as_ref().map_or(0, |list| list.storage_bytes())
    }
}
