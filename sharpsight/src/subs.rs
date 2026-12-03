//! Subtitles: a track's events decoded on a thread of their own (from the file's stream, or
//! a subtitle file beside it), and drawn at the display's resolution after VSR, so text
//! stays sharp and the upscaler never smears it. Text goes through libass; pictures (PGS,
//! VobSub) are resampled from their canvas to the screen.
//!
//! Two tracks can show at once: the second (for language learning, say) goes at the top.

use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use sharpsight_media::{BitmapRect, Media, SubEvent, SubtitleDecoder};
use sharpsight_subs::{Bitmap, BitmapSubs, PlainStyle, Rect, Renderer, SourcePixels, SourceRect};

use crate::demux::{Demuxer, Item, Role};
use crate::tracks::{Origin, Track};

/// How long picture subtitles are kept behind the position, and how far ahead a subtitle
/// file is read.
const KEEP_BEHIND: f64 = 30.0;
const READ_AHEAD: f64 = 60.0;

/// The subtitle settings, as saved.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SubSettings {
    /// Seconds later than the file says (negative: earlier).
    pub delay: f64,
    /// Size of dialogue, times the file's.
    pub scale: f64,
    /// Lifts bottom dialogue, in percent of the video's height.
    pub raise: f64,
    /// Lets dialogue sit in the black bars rather than over the picture.
    pub in_black_bars: bool,
    /// Gives plain-text subtitles (SRT and the like) `style`, rather than FFmpeg's default.
    pub restyle: bool,
    /// Gives ASS scripts' ordinary dialogue `style` too (signs keep theirs).
    pub restyle_ass: bool,
    pub style: TextStyle,
}

impl Default for SubSettings {
    fn default() -> Self {
        Self {
            delay: 0.0,
            scale: 1.0,
            raise: 0.0,
            in_black_bars: false,
            restyle: true,
            restyle_ass: false,
            style: TextStyle::default(),
        }
    }
}

/// [`PlainStyle`], saveable.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TextStyle {
    pub font: String,
    /// Pixels on a 1080-line picture.
    pub size: f64,
    pub colour: [u8; 4],
    pub outline_colour: [u8; 4],
    pub outline: f64,
    pub shadow: f64,
    pub shadow_colour: [u8; 4],
    pub bold: bool,
}

impl Default for TextStyle {
    fn default() -> Self {
        let p = PlainStyle::default();
        Self {
            font: p.font,
            size: p.size,
            colour: p.primary,
            outline_colour: p.outline,
            outline: p.outline_width,
            shadow: p.shadow,
            shadow_colour: p.shadow_colour,
            bold: p.bold,
        }
    }
}

impl SubSettings {
    fn libass(&self) -> sharpsight_subs::Settings {
        let s = &self.style;
        sharpsight_subs::Settings {
            scale: self.scale,
            raise: self.raise,
            in_black_bars: self.in_black_bars,
            plain_style: self.restyle.then(|| PlainStyle {
                font: s.font.clone(),
                size: s.size,
                primary: s.colour,
                outline: s.outline_colour,
                outline_width: s.outline,
                shadow: s.shadow,
                shadow_colour: s.shadow_colour,
                bold: s.bold,
            }),
            override_ass: self.restyle && self.restyle_ass,
        }
    }
}

/// A picture subtitle, its times as positions.
struct Picture {
    start: f64,
    end: Option<f64>,
    rects: Vec<BitmapRect>,
    canvas: (u32, u32),
}

#[derive(Default)]
struct Pictures {
    list: Vec<Picture>,
    /// Bumped whenever the list changes.
    generation: u64,
}

impl Pictures {
    fn add(&mut self, p: Picture) {
        // In order of start; one seen before (read again after a seek) replaces itself.
        let at = self.list.partition_point(|q| q.start < p.start - 1e-4);
        if self.list.get(at).is_some_and(|q| (q.start - p.start).abs() < 1e-4) {
            self.list[at] = p;
        } else {
            self.list.insert(at, p);
        }
        self.generation += 1;
    }

    /// PGS's empty display sets end what's showing.
    fn clear_at(&mut self, at: f64) {
        if let Some(q) = self.list.iter_mut().rev().find(|q| q.start <= at + 1e-4)
            && q.end.is_none_or(|e| e > at)
        {
            q.end = Some(at);
            self.generation += 1;
        }
    }

    fn prune(&mut self, now: f64) {
        let before = self.list.len();
        // Keep the latest one that's started, whatever its age (it may still be showing).
        let keep_from = self.list.partition_point(|q| q.start <= now).saturating_sub(1);
        let mut i = 0;
        self.list.retain(|q| {
            let keep = i >= keep_from || q.end.unwrap_or(q.start) > now - KEEP_BEHIND;
            i += 1;
            keep
        });
        if self.list.len() != before {
            self.generation += 1;
        }
    }

    /// The one showing at `t`.
    fn at(&self, t: f64) -> Option<usize> {
        let i = self.list.partition_point(|q| q.start <= t).checked_sub(1)?;
        self.list[i].end.is_none_or(|e| t < e).then_some(i)
    }
}

struct Shared {
    quit: AtomicBool,
    /// The position being shown (f64 bits), for reading subtitle files around it and
    /// forgetting old pictures.
    now: AtomicU64,
    pictures: Mutex<Pictures>,
    error: Mutex<Option<String>>,
}

/// One track's events, decoded on a thread.
struct Feed {
    shared: Arc<Shared>,
    /// For text: the libass track the thread adds events to.
    text: Option<Arc<Mutex<sharpsight_subs::Track>>>,
    thread: Option<std::thread::JoinHandle<()>>,
    /// The stream it reads from the demuxer, set back to passive when it stops.
    stream: Option<(Arc<Demuxer>, usize)>,
    /// The script header the text track was made from, and whether it's plain text.
    header: Option<(String, bool)>,
}

impl Drop for Feed {
    fn drop(&mut self) {
        self.shared.quit.store(true, Ordering::Relaxed);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
        if let Some((d, s)) = &self.stream {
            d.set_role(*s, Role::Passive);
        }
    }
}

/// Where a feed's packets come from.
enum From {
    Stream { demuxer: Arc<Demuxer>, stream: usize, start: f64 },
    File(Box<Media>),
}

impl Feed {
    fn start(track: &Track, demuxer: &Arc<Demuxer>, start: f64, renderer: Option<&Renderer>) -> Result<Self> {
        let (decoder, from, plain) = match &track.origin {
            Origin::Stream(s) => {
                let media = demuxer.media();
                let decoder = SubtitleDecoder::new(&media, *s)?;
                let codec = &media.info().streams[*s].codec;
                let plain = !matches!(codec.as_str(), "ass" | "ssa");
                (decoder, From::Stream { demuxer: demuxer.clone(), stream: *s, start }, plain)
            }
            Origin::File(path) => {
                let media = Media::open_subtitle_file(path).with_context(|| format!("opening {}", path.display()))?;
                let decoder = SubtitleDecoder::new(&media, 0)?;
                let ext = path.extension().map(|e| e.to_string_lossy().to_ascii_lowercase()).unwrap_or_default();
                (decoder, From::File(Box::new(media)), !matches!(ext.as_str(), "ass" | "ssa"))
            }
        };
        let header = (!track.bitmap)
            .then(|| (decoder.header().unwrap_or_else(|| sharpsight_subs::FFMPEG_DEFAULT_HEADER.to_string()), plain));
        let text = match &header {
            None => None,
            Some((h, plain)) => {
                let r = renderer.context("text subtitles need libass, which isn't installed")?;
                Some(Arc::new(Mutex::new(sharpsight_subs::Track::new(r, h, *plain)?)))
            }
        };
        let shared = Arc::new(Shared {
            quit: AtomicBool::new(false),
            now: AtomicU64::new(0f64.to_bits()),
            pictures: Mutex::new(Pictures::default()),
            error: Mutex::new(None),
        });
        let stream = match &from {
            From::Stream { demuxer, stream, .. } => {
                demuxer.set_role(*stream, Role::Sparse);
                Some((demuxer.clone(), *stream))
            }
            From::File(_) => None,
        };
        let (s, t) = (shared.clone(), text.clone());
        let thread = std::thread::Builder::new()
            .name("subtitles".into())
            .spawn(move || {
                let mut sink = Sink { shared: &s, text: t.as_deref() };
                let r = match from {
                    From::Stream { demuxer, stream, start } => from_stream(&demuxer, stream, start, decoder, &mut sink),
                    From::File(media) => from_file(*media, decoder, &mut sink),
                };
                if let Err(e) = r {
                    log::warn!("subtitles: {e:#}");
                    *s.error.lock().unwrap() = Some(format!("{e:#}"));
                }
            })
            .expect("starting the subtitle thread");
        Ok(Self { shared, text, thread: Some(thread), stream, header })
    }

    fn set_now(&self, t: f64) {
        self.shared.now.store(t.to_bits(), Ordering::Relaxed);
    }
}

/// Where decoded events go, with times shifted to positions by `offset`.
struct Sink<'a> {
    shared: &'a Shared,
    text: Option<&'a Mutex<sharpsight_subs::Track>>,
}

impl Sink<'_> {
    fn quit(&self) -> bool {
        self.shared.quit.load(Ordering::Relaxed)
    }

    fn now(&self) -> f64 {
        f64::from_bits(self.shared.now.load(Ordering::Relaxed))
    }

    fn put(&mut self, events: Vec<SubEvent>, offset: f64) {
        for e in events {
            match e {
                SubEvent::Ass { start, duration, line } => {
                    if let Some(t) = self.text {
                        // No duration (a stream that ends each line with the next): a few seconds.
                        t.lock().unwrap().add_event(&line, start - offset, duration.unwrap_or(5.0));
                    }
                }
                SubEvent::Bitmap { start, end, rects, canvas } => {
                    let mut p = self.shared.pictures.lock().unwrap();
                    p.prune(self.now());
                    p.add(Picture { start: start - offset, end: end.map(|e| e - offset), rects, canvas });
                }
                SubEvent::Clear { at } => self.shared.pictures.lock().unwrap().clear_at(at - offset),
            }
        }
    }

    fn clear_pictures(&self) {
        let mut p = self.shared.pictures.lock().unwrap();
        p.list.clear();
        p.generation += 1;
    }
}

fn from_stream(
    demuxer: &Demuxer,
    stream: usize,
    start: f64,
    mut decoder: SubtitleDecoder,
    sink: &mut Sink,
) -> Result<()> {
    let reader = demuxer.reader(stream);
    let mut serial = reader.serial().0;
    while !sink.quit() {
        let Some((s, item)) = reader.next(Duration::from_millis(100)) else { continue };
        if s != serial {
            // A seek: what the decoder holds is from before it. Text events stay (libass
            // ignores them when they come again); pictures are read again.
            decoder.flush();
            sink.clear_pictures();
            serial = s;
        }
        if let Item::Packet(p) = item {
            match decoder.decode(&p) {
                Ok(events) => sink.put(events, start),
                Err(e) => log::debug!("a subtitle packet: {e:#}"),
            }
        }
    }
    Ok(())
}

fn from_file(mut media: Media, mut decoder: SubtitleDecoder, sink: &mut Sink) -> Result<()> {
    let text = sink.text.is_some();
    // Text is small: all of it, at once. Pictures, only around the position.
    let mut read_to = f64::NEG_INFINITY;
    let mut from = 0.0;
    let mut ended = false;
    while !sink.quit() {
        let now = sink.now();
        if !text && (now < from || now > read_to + READ_AHEAD) && read_to > f64::NEG_INFINITY {
            // Moved outside what's been read: start again from just before.
            let to = (now - KEEP_BEHIND).max(0.0);
            media.seek(to)?;
            decoder.flush();
            sink.clear_pictures();
            (from, read_to, ended) = (to, f64::NEG_INFINITY, false);
        }
        if ended || (!text && read_to > now + READ_AHEAD) {
            std::thread::sleep(Duration::from_millis(100));
            continue;
        }
        match media.read_packet()? {
            Some(p) => {
                if let Some(t) = p.pts.or(p.dts) {
                    read_to = read_to.max(t);
                }
                match decoder.decode(&p) {
                    Ok(events) => sink.put(events, 0.0),
                    Err(e) => log::debug!("a subtitle packet: {e:#}"),
                }
            }
            None => {
                ended = true;
                read_to = read_to.max(f64::MAX / 2.0);
            }
        }
    }
    Ok(())
}

/// What's showing and where, between frames.
#[derive(Default)]
struct Shown {
    /// What the pictures were placed for: the picture, the list's generation, and the layout.
    picture: Option<(Option<usize>, u64, (u32, u32), Rect, u64)>,
    bitmaps: Vec<Bitmap>,
}

/// A track showing: its feed, and its own libass renderer (each keeps the last frame).
struct Showing {
    feed: Feed,
    renderer: Option<Renderer>,
    shown: Shown,
    /// The second track, drawn at the top.
    top: bool,
}

/// The subtitles of an open file.
pub struct Subs {
    demuxer: Arc<Demuxer>,
    start: f64,
    /// The file's fonts, for each renderer made.
    fonts: Vec<(String, Arc<[u8]>)>,
    storage: (u32, u32),
    main: Option<Showing>,
    second: Option<Showing>,
    /// Tracks being got ready (libass's first look at the system's fonts can take a
    /// second), for the main subtitles or the second.
    pending: Vec<(bool, mpsc::Receiver<Result<Showing>>)>,
    /// Something's gone, so the display needs telling.
    dirty: bool,
    /// Why subtitles can't show, for the panel.
    pub error: Option<String>,
    /// What was last handed to the display.
    out: Vec<Bitmap>,
    layout: Option<((u32, u32), Rect)>,
    settings: Option<SubSettings>,
    /// How long the last drawing took, in ms.
    pub draw_ms: f32,
}

impl Subs {
    pub fn new(demuxer: Arc<Demuxer>, start: f64, video: (u32, u32)) -> Self {
        let fonts = demuxer
            .info()
            .attachments
            .iter()
            .filter(|a| is_font(a.filename.as_deref(), a.mime.as_deref()))
            .map(|a| (a.filename.clone().unwrap_or_else(|| format!("font{}", a.stream)), Arc::from(a.data.as_slice())))
            .collect::<Vec<_>>();
        if !fonts.is_empty() {
            log::debug!("{} fonts attached", fonts.len());
        }
        Self {
            demuxer,
            start,
            fonts,
            storage: video,
            main: None,
            second: None,
            pending: Vec::new(),
            dirty: false,
            error: None,
            out: Vec::new(),
            layout: None,
            settings: None,
            draw_ms: 0.0,
        }
    }

    /// Shows `track` (None: nothing), as the main subtitles or the second ones at the top.
    /// It's got ready on a thread, and shows from a later [`draw`](Self::draw).
    pub fn show(&mut self, track: Option<&Track>, second: bool, settings: &SubSettings) {
        let slot = if second { &mut self.second } else { &mut self.main };
        *slot = None;
        self.pending.retain(|(s, _)| *s != second);
        self.error = None;
        self.dirty = true;
        let Some(track) = track else { return };
        let (tx, rx) = mpsc::channel();
        let (track, demuxer, start, fonts, storage, settings) =
            (track.clone(), self.demuxer.clone(), self.start, self.fonts.clone(), self.storage, settings.clone());
        std::thread::Builder::new()
            .name("subtitle setup".into())
            .spawn(move || {
                let t = Instant::now();
                let made = Showing::make(&track, &demuxer, start, &fonts, storage, second, &settings)
                    .with_context(|| format!("subtitles {}", track.label));
                log::debug!("subtitles {} ready in {:.0} ms", track.label, t.elapsed().as_secs_f64() * 1000.0);
                let _ = tx.send(made);
            })
            .expect("starting a thread");
        self.pending.push((second, rx));
    }

    /// Takes in tracks that have got ready.
    fn take_ready(&mut self) {
        let mut i = 0;
        while i < self.pending.len() {
            match self.pending[i].1.try_recv() {
                Err(mpsc::TryRecvError::Empty) => i += 1,
                got => {
                    let (second, _) = self.pending.remove(i);
                    match got {
                        Ok(Ok(s)) => {
                            *(if second { &mut self.second } else { &mut self.main }) = Some(s);
                            // Its renderer hasn't been told the layout or settings.
                            self.layout = None;
                            self.settings = None;
                        }
                        Ok(Err(e)) => {
                            log::warn!("{e:#}");
                            self.error = Some(format!("{e:#}"));
                        }
                        Err(_) => {}
                    }
                }
            }
        }
    }

    /// Draws what shows at position `t` in a `display`-sized frame with the video at
    /// `video`. Some (perhaps empty) when it's changed since the last call.
    pub fn draw(&mut self, t: f64, display: (u32, u32), video: Rect, settings: &SubSettings) -> Option<&[Bitmap]> {
        let started = Instant::now();
        self.take_ready();
        let layout_changed = self.layout != Some((display, video));
        let settings_changed = self.settings.as_ref() != Some(settings);
        let t = t - settings.delay;
        let mut changed = std::mem::take(&mut self.dirty);
        for s in [&mut self.main, &mut self.second].into_iter().flatten() {
            s.feed.set_now(t);
            if let Some(e) = s.feed.shared.error.lock().unwrap().take() {
                self.error = Some(e);
            }
            changed |= s.draw(t, display, video, settings, layout_changed, settings_changed);
        }
        self.layout = Some((display, video));
        if settings_changed {
            self.settings = Some(settings.clone());
        }
        if !changed {
            return None;
        }
        self.out.clear();
        for s in [&self.main, &self.second].into_iter().flatten() {
            self.out.extend(s.shown.bitmaps.iter().cloned());
        }
        self.draw_ms = started.elapsed().as_secs_f32() * 1000.0;
        if self.draw_ms > 8.0 {
            log::debug!("drawing subtitles took {:.1} ms", self.draw_ms);
        }
        Some(&self.out)
    }

    pub fn showing(&self) -> bool {
        self.main.is_some() || self.second.is_some()
    }

    /// Still getting a track ready (so draw again soon).
    pub fn waiting(&self) -> bool {
        !self.pending.is_empty()
    }
}

impl Showing {
    fn make(
        track: &Track,
        demuxer: &Arc<Demuxer>,
        start: f64,
        fonts: &[(String, Arc<[u8]>)],
        storage: (u32, u32),
        top: bool,
        settings: &SubSettings,
    ) -> Result<Self> {
        let renderer = if track.bitmap {
            None
        } else {
            let mut r = Renderer::new()?;
            for (name, data) in fonts {
                if let Err(e) = r.add_font(name, data) {
                    log::warn!("font {name}: {e:#}");
                }
            }
            r.set_storage_size(storage.0, storage.1);
            // The slow part, done here rather than on the first frame drawn.
            r.load_fonts();
            Some(r)
        };
        let feed = Feed::start(track, demuxer, start, renderer.as_ref())?;
        let mut renderer = renderer;
        if let (Some(r), Some((header, plain))) = (&mut renderer, &feed.header)
            && let Err(e) = warm_up(r, header, *plain, settings)
        {
            log::debug!("warming up libass: {e:#}");
        }
        Ok(Showing { feed, renderer, shown: Shown::default(), top })
    }

    /// Brings `shown` up to date; true if it changed.
    fn draw(
        &mut self,
        t: f64,
        display: (u32, u32),
        video: Rect,
        settings: &SubSettings,
        layout_changed: bool,
        settings_changed: bool,
    ) -> bool {
        let mut bitmaps = if let (Some(r), Some(track)) = (&mut self.renderer, &self.feed.text) {
            if layout_changed {
                r.set_frame(display.0, display.1, video);
            }
            if settings_changed {
                let mut s = settings.libass();
                if self.top {
                    // At the top, it isn't lifted.
                    s.raise = 0.0;
                }
                r.set_settings(s);
            }
            let track = track.lock().unwrap();
            match r.render(&track, t) {
                Some(frame) => frame.bitmaps.clone(),
                None => return false,
            }
        } else {
            let pictures = self.feed.shared.pictures.lock().unwrap();
            let i = pictures.at(t);
            let key = (i, pictures.generation, display, video, settings_key(settings));
            if self.shown.picture == Some(key) {
                return false;
            }
            self.shown.picture = Some(key);
            match i {
                None => Vec::new(),
                Some(i) => {
                    let p = &pictures.list[i];
                    let canvas = if p.canvas.0 > 0 && p.canvas.1 > 0 { p.canvas } else { self.feed_canvas(video) };
                    let rects: Vec<SourceRect> = p
                        .rects
                        .iter()
                        .map(|r| SourceRect {
                            x: r.x,
                            y: r.y,
                            w: r.w,
                            h: r.h,
                            pixels: SourcePixels::Rgba { data: &r.rgba, stride: r.w as usize * 4 },
                        })
                        .collect();
                    let mut place = BitmapSubs::from_settings(&settings.libass());
                    if self.top {
                        place.raise = 0.0;
                    }
                    place.place(canvas.0, canvas.1, display.0, display.1, video, &rects)
                }
            }
        };
        if self.top {
            to_top(&mut bitmaps, video);
        }
        self.shown.bitmaps = bitmaps;
        true
    }

    fn feed_canvas(&self, video: Rect) -> (u32, u32) {
        (video.w.max(1), video.h.max(1))
    }
}

/// Draws a line in each of the script's styles (plain, italic and bold) once, so libass
/// has found their fonts before the first real frame: that can take a few hundred ms, which
/// would stall playback.
fn warm_up(warm: &mut Renderer, header: &str, plain: bool, settings: &SubSettings) -> Result<()> {
    warm.set_settings(settings.libass());
    warm.set_frame(1280, 720, Rect::new(0, 0, 1280, 720));
    let mut t = sharpsight_subs::Track::new(warm, header, plain)?;
    let styles = header
        .lines()
        .filter_map(|l| l.strip_prefix("Style:"))
        .filter_map(|l| l.split(',').next())
        .map(str::trim)
        .collect::<Vec<_>>();
    let styles = if styles.is_empty() { vec!["Default"] } else { styles };
    for (i, style) in styles.iter().enumerate() {
        t.add_event(&format!("{i},0,{style},,0,0,0,,Ag {{\\i1}}Ag{{\\i0\\b1}} Ag"), 0.0, 1.0);
    }
    warm.render(&t, 0.5);
    Ok(())
}

/// The settings that change where pictures go, as a number to compare.
fn settings_key(s: &SubSettings) -> u64 {
    (s.scale * 1000.0) as u64 ^ (((s.raise * 1000.0) as u64) << 24)
}

/// Moves what's in the video's bottom half to its top (the second subtitles), leaving
/// signs and other placed text where they are.
fn to_top(bitmaps: &mut [Bitmap], video: Rect) {
    let mid = video.y + video.h as i32 / 2;
    let bottom: Vec<usize> = (0..bitmaps.len()).filter(|&i| bitmaps[i].y + bitmaps[i].h as i32 / 2 > mid).collect();
    let Some(top) = bottom.iter().map(|&i| bitmaps[i].y).min() else { return };
    let to = video.y + (video.h as f64 * 0.04) as i32;
    for i in bottom {
        bitmaps[i].y += to - top;
    }
}

fn is_font(name: Option<&str>, mime: Option<&str>) -> bool {
    let ext = name.and_then(|n| Path::new(n).extension()).map(|e| e.to_string_lossy().to_ascii_lowercase());
    matches!(ext.as_deref(), Some("ttf" | "otf" | "ttc" | "otc" | "woff" | "woff2"))
        || mime.is_some_and(|m| m.contains("font") || m.contains("truetype") || m.contains("opentype"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pic(start: f64, end: Option<f64>) -> Picture {
        Picture { start, end, rects: Vec::new(), canvas: (1920, 1080) }
    }

    #[test]
    fn pictures_show_until_their_end_or_the_next() {
        let mut p = Pictures::default();
        p.add(pic(1.0, None));
        p.add(pic(5.0, Some(7.0)));
        p.add(pic(3.0, None));
        assert_eq!(p.list.iter().map(|q| q.start).collect::<Vec<_>>(), [1.0, 3.0, 5.0]);
        assert_eq!(p.at(0.5), None);
        assert_eq!(p.at(2.0), Some(0));
        p.clear_at(4.0);
        assert_eq!(p.at(3.5), Some(1));
        assert_eq!(p.at(4.5), None);
        assert_eq!(p.at(6.0), Some(2));
        assert_eq!(p.at(8.0), None);
        // Read again after a seek: not twice.
        p.add(pic(3.0, Some(4.0)));
        assert_eq!(p.list.len(), 3);
        p.prune(100.0);
        assert_eq!(p.list.len(), 1);
    }

    #[test]
    fn fonts_by_name_or_type() {
        assert!(is_font(Some("Foo.TTF"), None));
        assert!(is_font(None, Some("application/x-truetype-font")));
        assert!(!is_font(Some("cover.jpg"), Some("image/jpeg")));
    }
}
