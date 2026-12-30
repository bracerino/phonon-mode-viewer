//! H.264 encoding (OpenH264) and a minimal MP4 writer.
use openh264::encoder::{Encoder, EncoderConfig, RateControlMode};
use openh264::formats::{RgbSliceU8, YUVBuffer};
use openh264::OpenH264API;
use std::io::Write;
use std::path::PathBuf;

pub struct Recorder {
    enc: Encoder,
    path: PathBuf,
    size: (usize, usize),
    fps: u32,
    data: Vec<u8>, // all frames, length-prefixed NAL units
    sizes: Vec<u32>,
    keys: Vec<u32>, // 1-based numbers of the key frames
    sps: Vec<u8>,
    pps: Vec<u8>,
}

impl Recorder {
    /// width and height must be even.
    pub fn new(path: PathBuf, size: (usize, usize), fps: u32) -> Result<Self, String> {
        let bits = (size.0 * size.1) as f32 * fps as f32 * 0.14;
        let cfg = EncoderConfig::new()
            .set_bitrate_bps(bits.clamp(3e6, 60e6) as u32)
            .max_frame_rate(fps as f32)
            .enable_skip_frame(false)
            .rate_control_mode(RateControlMode::Quality);
        let enc = Encoder::with_api_config(OpenH264API::from_source(), cfg).map_err(|e| e.to_string())?;
        Ok(Self { enc, path, size, fps, data: vec![], sizes: vec![], keys: vec![], sps: vec![], pps: vec![] })
    }

    pub fn frame(&mut self, rgb: &[u8]) -> Result<(), String> {
        let yuv = YUVBuffer::from_rgb8_source(RgbSliceU8::new(rgb, self.size));
        if self.sizes.len() as u32 % (2 * self.fps) == 0 {
            self.enc.force_intra_frame(); // a key frame every 2 s keeps the video seekable
        }
        let stream = self.enc.encode(&yuv).map_err(|e| e.to_string())?.to_vec();
        let before = self.data.len();
        let mut key = false;
        for nal in split_annex_b(&stream) {
            match nal[0] & 31 {
                7 => self.sps = nal.to_vec(),
                8 => self.pps = nal.to_vec(),
                t => {
                    key |= t == 5;
                    self.data.extend((nal.len() as u32).to_be_bytes());
                    self.data.extend(nal);
                }
            }
        }
        if self.data.len() == before {
            return Err("the video encoder dropped a frame".into());
        }
        self.sizes.push((self.data.len() - before) as u32);
        if key {
            self.keys.push(self.sizes.len() as u32);
        }
        Ok(())
    }

    pub fn finish(self) -> Result<PathBuf, String> {
        if self.sps.len() < 4 || self.pps.is_empty() {
            return Err("the video encoder gave no stream header".into());
        }
        let mut f = std::fs::File::create(&self.path).map_err(|e| e.to_string())?;
        f.write_all(&self.header()).and_then(|_| f.write_all(&self.data)).map_err(|e| e.to_string())?;
        Ok(self.path)
    }

    /// ftyp + moov + the mdat box header (one chunk that starts right after it).
    fn header(&self) -> Vec<u8> {
        let ftyp = boxed(b"ftyp", &[b"isom", &[0, 0, 2, 0][..], b"isomiso2avc1mp41"].concat());
        let moov = |offset: u32| self.moov(offset);
        let offset = (ftyp.len() + moov(0).len() + 8) as u32;
        let mut out = ftyp;
        out.extend(moov(offset));
        out.extend((self.data.len() as u32 + 8).to_be_bytes());
        out.extend(b"mdat");
        out
    }

    fn moov(&self, offset: u32) -> Vec<u8> {
        const TICK: u32 = 1000;
        let n = self.sizes.len() as u32;
        let (scale, dur) = (self.fps * TICK, n * TICK); // media time scale
        let ms = (n as u64 * 1000 / self.fps as u64) as u32;
        let (w, h) = (self.size.0 as u32, self.size.1 as u32);
        let be = |v: &[u32]| v.iter().flat_map(|x| x.to_be_bytes()).collect::<Vec<u8>>();
        let matrix = be(&[0x10000, 0, 0, 0, 0x10000, 0, 0, 0, 0x40000000]);
        let mvhd = boxed(
            b"mvhd",
            &[be(&[0, 0, 0, 1000, ms, 0x10000, 0x01000000, 0, 0]), matrix.clone(), be(&[0; 6]), be(&[2])].concat(),
        );
        let tkhd = boxed(b"tkhd", &[be(&[3, 0, 0, 1, 0, ms, 0, 0, 0, 0]), matrix, be(&[w << 16, h << 16])].concat());
        let mdhd = boxed(b"mdhd", &be(&[0, 0, 0, scale, dur, 0x55c40000]));
        let hdlr = boxed(b"hdlr", &[&be(&[0, 0]), &b"vide"[..], &be(&[0, 0, 0]), b"VideoHandler\0"].concat());
        let vmhd = boxed(b"vmhd", &be(&[1, 0, 0]));
        let dinf = boxed(b"dinf", &boxed(b"dref", &[be(&[0, 1]), boxed(b"url ", &be(&[1]))].concat()));
        let u16b = |v: usize| (v as u16).to_be_bytes().to_vec();
        let avcc = boxed(
            b"avcC",
            &[
                vec![1, self.sps[1], self.sps[2], self.sps[3], 0xff, 0xe1],
                u16b(self.sps.len()),
                self.sps.clone(),
                vec![1],
                u16b(self.pps.len()),
                self.pps.clone(),
            ]
            .concat(),
        );
        let avc1 = boxed(
            b"avc1",
            &[
                be(&[0, 1, 0, 0, 0, 0]),
                u16b(self.size.0),
                u16b(self.size.1),
                be(&[0x480000, 0x480000, 0]),
                vec![0, 1],
                vec![0; 32],
                vec![0, 0x18, 0xff, 0xff],
                avcc,
            ]
            .concat(),
        );
        let stbl = [
            boxed(b"stsd", &[be(&[0, 1]), avc1].concat()),
            boxed(b"stts", &be(&[0, 1, n, TICK])),
            boxed(b"stss", &[be(&[0, self.keys.len() as u32]), be(&self.keys)].concat()),
            boxed(b"stsc", &be(&[0, 1, 1, n, 1])),
            boxed(b"stsz", &[be(&[0, 0, n]), be(&self.sizes)].concat()),
            boxed(b"stco", &be(&[0, 1, offset])),
        ]
        .concat();
        let minf = boxed(b"minf", &[vmhd, dinf, boxed(b"stbl", &stbl)].concat());
        let mdia = boxed(b"mdia", &[mdhd, hdlr, minf].concat());
        boxed(b"moov", &[mvhd, boxed(b"trak", &[tkhd, mdia].concat())].concat())
    }
}

fn boxed(name: &[u8; 4], body: &[u8]) -> Vec<u8> {
    [&(body.len() as u32 + 8).to_be_bytes()[..], name, body].concat()
}

/// NAL units of an Annex-B stream (separated by 00 00 01 or 00 00 00 01).
fn split_annex_b(s: &[u8]) -> Vec<&[u8]> {
    let starts: Vec<usize> = (0..s.len().saturating_sub(2)).filter(|i| s[*i..*i + 3] == [0, 0, 1]).collect();
    let mut out = vec![];
    for (k, i) in starts.iter().enumerate() {
        let mut nal = &s[i + 3..starts.get(k + 1).copied().unwrap_or(s.len())];
        while let [rest @ .., 0] = nal {
            nal = rest;
        }
        if !nal.is_empty() {
            out.push(nal);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writes_an_mp4() {
        let (w, h) = (320, 200);
        let path = std::env::temp_dir().join("pmv_test.mp4");
        let mut r = Recorder::new(path.clone(), (w, h), 30).unwrap();
        for k in 0..70 {
            let rgb: Vec<u8> =
                (0..w * h).flat_map(|p| [(p % w) as u8, (p / w) as u8, (3 * k) as u8]).collect();
            r.frame(&rgb).unwrap();
        }
        assert_eq!(r.keys, [1, 61]);
        r.finish().unwrap();
        assert!(std::fs::metadata(path).unwrap().len() > 2000);
    }
}
