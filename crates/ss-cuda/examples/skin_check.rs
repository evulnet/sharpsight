//! Runs the skin texture kernels on one raw 8-bit 4:2:0 frame (planar, limited range), to
//! compare with the trained network: `skin_check IN.yuv WIDTH HEIGHT OUT.y [STRENGTH]`.
//! Writes the new luma, and prints how long the kernels took.
use anyhow::Result;
use sharpsight_cuda::kernels::{ChromaLocation, Colours, YuvMatrix, YuvPicture};
use sharpsight_cuda::skin::{Skin, SkinBuffers};
use sharpsight_cuda::{Copy2d, Cuda, DeviceBuffer, PinnedBuffer, Stream};

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let (w, h): (u32, u32) = (a[2].parse()?, a[3].parse()?);
    let strength: f32 = a.get(5).map_or(Ok(1.0), |s| s.parse())?;
    let data = std::fs::read(&a[1])?;
    let (ys, cs) = ((w * h) as usize, (w * h / 4) as usize);
    let cuda = Cuda::get()?;
    let stream = Stream::new(cuda)?;
    let mut host = PinnedBuffer::new(cuda, ys + 2 * cs)?;
    host.bytes_mut().copy_from_slice(&data[..ys + 2 * cs]);
    let dev = DeviceBuffer::new(cuda, ys + 2 * cs)?;
    let yuv = YuvPicture {
        planes: [dev.ptr(), dev.ptr() + ys as u64, dev.ptr() + (ys + cs) as u64],
        pitches: [w as usize, (w / 2) as usize, (w / 2) as usize],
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
    let skin = Skin::get(cuda)?;
    let bufs = SkinBuffers::new(cuda, w, h, 1)?;
    let out_host = PinnedBuffer::new(cuda, ys)?;
    unsafe {
        Copy2d { src: host.mem(ys + 2 * cs), dst: dev.mem(ys + 2 * cs), row_bytes: ys + 2 * cs, rows: 1 }
            .enqueue(&stream)?;
        let mut out = (0, 0);
        for _ in 0..3 {
            out = skin.apply(&stream, &yuv, &bufs, strength)?;
        }
        stream.sync()?;
        let t = std::time::Instant::now();
        for _ in 0..50 {
            skin.apply(&stream, &yuv, &bufs, strength)?;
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
