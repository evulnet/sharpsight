//! Runs the upscaling kernels on three pictures in a row (packed 10-bit RGB, 4 bytes a
//! pixel, as `upscale_check IN.rgb WIDTH HEIGHT OUT.rgb [STRENGTH] [full]`), to compare with the
//! trained network. Writes the third upscaled (from all three, twice the size, packed the
//! same way), and prints how long the kernels took.
use anyhow::Result;
use sharpsight_cuda::deblur::Step;
use sharpsight_cuda::kernels::Packed;
use sharpsight_cuda::upscale::{Net, Upscale, UpscaleBuffers};
use sharpsight_cuda::{Copy2d, Cuda, DeviceBuffer, PinnedBuffer, Stream};

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let (w, h): (u32, u32) = (a[2].parse()?, a[3].parse()?);
    let strength: f32 = a.get(5).map_or(Ok(1.0), |s| s.parse())?;
    let net = if a.get(6).is_some_and(|s| s == "full") { Net::Full } else { Net::Half };
    let data = std::fs::read(&a[1])?;
    let bytes = (w * h * 4) as usize;
    let cuda = Cuda::get()?;
    let stream = Stream::new(cuda)?;
    let mut host = PinnedBuffer::new(cuda, 3 * bytes)?;
    host.bytes_mut().copy_from_slice(&data[..3 * bytes]);
    let dev = DeviceBuffer::new(cuda, 3 * bytes)?;
    let out = DeviceBuffer::new(cuda, 4 * bytes)?;
    let pic = |i: usize| Packed {
        ptr: dev.ptr() + (i * bytes) as u64,
        pitch: w as usize * 4,
        width: w,
        height: h,
        ten_bit: true,
    };
    let big = Packed { ptr: out.ptr(), pitch: w as usize * 8, width: w * 2, height: h * 2, ten_bit: true };
    let up = Upscale::get(cuda, net)?;
    let mut bufs = UpscaleBuffers::new(cuda, net, w, h)?;
    let out_host = PinnedBuffer::new(cuda, 4 * bytes)?;
    // SAFETY: our buffers, of the sizes given, kept till the stream's synced.
    unsafe {
        Copy2d { src: host.mem(3 * bytes), dst: dev.mem(3 * bytes), row_bytes: 3 * bytes, rows: 1 }.enqueue(&stream)?;
        up.apply(&stream, &pic(0), &big, None, &mut bufs, strength, Step::Restart)?;
        up.apply(&stream, &pic(1), &big, None, &mut bufs, strength, Step::Next)?;
        up.apply(&stream, &pic(2), &big, None, &mut bufs, strength, Step::Next)?;
        stream.sync()?;
        let t = std::time::Instant::now();
        for _ in 0..50 {
            up.apply(&stream, &pic(2), &big, None, &mut bufs, strength, Step::Same)?;
        }
        stream.sync()?;
        println!("{:.3} ms a frame", t.elapsed().as_secs_f64() * 1000.0 / 50.0);
        Copy2d { src: out.mem(4 * bytes), dst: out_host.mem(4 * bytes), row_bytes: 4 * bytes, rows: 1 }
            .enqueue(&stream)?;
        stream.sync()?;
    }
    std::fs::write(&a[4], out_host.bytes())?;
    Ok(())
}
