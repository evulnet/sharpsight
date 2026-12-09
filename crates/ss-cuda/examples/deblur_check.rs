//! Runs the motion deblur kernels on three raw 8-bit luma frames in a row (limited range),
//! to compare with the trained network: `deblur_check IN.y WIDTH HEIGHT OUT.y [STRENGTH]
//! [denoise]` (the denoiser's weights instead).
//! Writes the third frame's new luma (from all three), and prints how long the kernels took.
use anyhow::Result;
use sharpsight_cuda::deblur::{Deblur, DeblurBuffers, Net, Step};
use sharpsight_cuda::kernels::{ChromaLocation, Colours, YuvMatrix, YuvPicture};
use sharpsight_cuda::{Copy2d, Cuda, DeviceBuffer, PinnedBuffer, Stream};

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let (w, h): (u32, u32) = (a[2].parse()?, a[3].parse()?);
    let strength: f32 = a.get(5).map_or(Ok(1.0), |s| s.parse())?;
    let data = std::fs::read(&a[1])?;
    let ys = (w * h) as usize;
    let cuda = Cuda::get()?;
    let stream = Stream::new(cuda)?;
    let mut host = PinnedBuffer::new(cuda, 3 * ys)?;
    host.bytes_mut().copy_from_slice(&data[..3 * ys]);
    let dev = DeviceBuffer::new(cuda, 3 * ys)?;
    let pic = |i: usize| YuvPicture {
        planes: [dev.ptr() + (i * ys) as u64, 0, 0],
        pitches: [w as usize, 0, 0],
        width: w,
        height: h,
        bytes: 1,
        bits: 8,
        msb_aligned: false,
        chroma_shift: (1, 1),
        interleaved: false,
        matrix: YuvMatrix::Bt709,
        full_range: false,
        chroma_location: ChromaLocation::default(),
        colours: Colours::default(),
        proxy: 0,
    };
    let net = if a.get(6).is_some_and(|s| s == "denoise") { Net::Denoise } else { Net::Deblur };
    let deblur = Deblur::get(cuda, net)?;
    let mut bufs = DeblurBuffers::new(cuda, net, w, h, 1)?;
    let out_host = PinnedBuffer::new(cuda, ys)?;
    unsafe {
        Copy2d { src: host.mem(3 * ys), dst: dev.mem(3 * ys), row_bytes: 3 * ys, rows: 1 }.enqueue(&stream)?;
        deblur.apply(&stream, &pic(0), &mut bufs, strength, Step::Restart)?;
        deblur.apply(&stream, &pic(1), &mut bufs, strength, Step::Next)?;
        let out = deblur.apply(&stream, &pic(2), &mut bufs, strength, Step::Next)?;
        stream.sync()?;
        let t = std::time::Instant::now();
        for _ in 0..50 {
            deblur.apply(&stream, &pic(2), &mut bufs, strength, Step::Same)?;
        }
        stream.sync()?;
        println!("{:.3} ms a frame", t.elapsed().as_secs_f64() * 1000.0 / 50.0);
        Copy2d {
            src: sharpsight_cuda::Mem::Device { ptr: out.0, pitch: out.1 },
            dst: out_host.mem(w as usize),
            row_bytes: w as usize,
            rows: h as usize,
        }
        .enqueue(&stream)?;
        stream.sync()?;
    }
    std::fs::write(&a[4], out_host.bytes())?;
    Ok(())
}
