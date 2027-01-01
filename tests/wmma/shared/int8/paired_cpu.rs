// Standalone CPU tests. test_stage.py injects the same span guard and helper
// as the staged crate, then builds this file without linking HIP.
mod resident {
    use std::{cell::RefCell, ffi::CStr};

    type Result<T> = std::result::Result<T, &'static str>;
    const Q8_0: u32 = 3;
    const WEIGHT_BYTES: usize = 2048 * 256 / 32 * 34;
    #[derive(Clone, Copy)]
    struct Span(u64, usize);
    impl From<Span> for u64 {
        fn from(s: Span) -> Self { s.0 }
    }
    impl Span {
        fn size(self) -> usize { self.1 }
    }
    #[derive(Clone, Copy)]
    enum BlockKernel { Quant }
    #[derive(Clone, Copy)]
    struct Matrix {
        enc: u32,
        cols: usize,
        rows: usize,
        stride: usize,
        blocks: Option<BlockKernel>,
        data: Span,
    }
    #[derive(Debug, Copy, Clone, PartialEq)]
    enum Step { Ordinary(usize), Pack, Pair(usize), Finish(usize) }
    use Step::*;
    struct Gpu {
        enabled: bool,
        window: Option<()>,
        capture: bool,
        fail: Option<Step>,
        log: RefCell<Vec<Step>>,
    }
    impl Default for Gpu {
        fn default() -> Self {
            Self { enabled: true, window:None, capture:false, fail:None, log:RefCell::default() }
        }
    }
    impl Gpu {
        fn shared_pair_enabled(&self) -> bool { self.enabled }
        fn capturing(&self) -> bool { self.capture }
        fn event(&self, step:Step) -> Result<()> {
            self.log.borrow_mut().push(step);
            if Some(step)==self.fail { Err("injected failure") } else { Ok(()) }
        }
        fn grid(&self, symbol:&CStr, label:&str, dims:[usize;2], threads:usize, args:&mut [u64]) -> Result<()> {
            assert_eq!(symbol,c"si8p_short");
            assert_eq!(label,"si8p_short");
            assert_eq!(threads,128);
            assert_eq!(args.len(),9);
            let i = (args[0]-0x10000000)/0x200000;
            let n = args[7];
            assert_eq!(dims,[16,(n as usize).div_ceil(64)]);
            assert_eq!(args,[0x10000000+i*0x200000,0x10100000+i*0x200000,
                0x3000000,0x2000000,0x2100000,2048,256,n,n+64]);
            self.event(Pair(i as usize))
        }
    }
    fn pack_into(g:&Gpu, input:Span, dims:(usize,usize), n:usize, layout:u32,
                 routes:Option<Span>, q:Span) -> Result<Span> {
        assert_eq!(input.0,0x1000000);
        assert_eq!(dims,(2048,2048));
        assert!((9..=128).contains(&n));
        assert_eq!(layout,1);
        assert!(routes.is_none());
        g.event(Pack)?;
        Ok(q)
    }
    include!(env!("SPUD_CPU_GUARD"));
    include!(env!("SPUD_CPU_PAIR"));

    #[derive(Clone)]
    struct Fixture {
        input:Span,
        output:[Span;2],
        q:Span,
        dst:Span,
        aux:[Span;5],
        pairs:[[Option<Matrix>;2];5],
    }
    impl Fixture {
        fn new() -> Self {
            Self {
                input:Span(0x1000000,128*2048*4),
                output:[Span(0x2000000,128*256*4), Span(0x2100000,128*256*4)],
                q:Span(0x3000000,192*16*144),
                dst:Span(0x4000000,2048*2*256*4*5),
                aux:std::array::from_fn(|i|Span(0x6000000+i as u64*512,512)),
                pairs:std::array::from_fn(|i| std::array::from_fn(|j|Some(Matrix {
                    enc:Q8_0, cols:2048, rows:256, stride:WEIGHT_BYTES,
                    blocks:Some(BlockKernel::Quant),
                    data:Span(0x10000000+(i*2+j) as u64*0x100000,WEIGHT_BYTES)
                }))),
            }
        }
        fn run(&self,g:&Gpu,n:usize) -> Result<()> {
            Matrix::project_paired_rows(
                g,self.input,n,self.q,self.output,
                self.pairs.each_ref().map(|p| p.each_ref().map(Option::as_ref)),
                self.dst,self.aux,|i|g.event(Ordinary(i)),|i|g.event(Finish(i)))
        }
        fn fallback(&self,g:Gpu,n:usize) {
            self.run(&g,n).unwrap();
            let expected:Vec<_>=(0..5).flat_map(|i|[Ordinary(i),Finish(i)]).collect();
            assert_eq!(*g.log.borrow(),expected);
        }
    }

    #[test]
    fn one_pack_per_scope_exact_launch_order() {
        for n in [9,16,32,63,64,65,127,128] {
            let f=Fixture::new();
            let g=Gpu::default();
            f.run(&g,n).unwrap();
            f.run(&g,n).unwrap();
            let mut expected=vec![Pack];
            expected.extend((0..5).flat_map(|i|[Pair(i),Finish(i)]));
            assert_eq!(*g.log.borrow(),expected.repeat(2));
        }
    }
    #[test]
    fn normal_paths() {
        let f=Fixture::new();
        for n in [0,1,2,8,129,768] { f.fallback(Gpu::default(),n); }
        f.fallback(Gpu{enabled:false,..Gpu::default()},128);
        f.fallback(Gpu{capture:true,..Gpu::default()},128);
        f.fallback(Gpu{window:Some(()),..Gpu::default()},128);
    }
    #[test]
    fn mixed_last_pair_falls_back_before_first_write() {
        for change in 0..8 {
            let mut f=Fixture::new();
            let m=f.pairs[4][1].as_mut().unwrap();
            match change {
                0=>m.enc=4,
                1=>m.cols=1024,
                2=>m.rows=512,
                3=>m.stride+=1,
                4=>m.blocks=None,
                5=>m.data.1-=1,
                6=>m.data.0+=1,
                _=>f.pairs[4][1]=None,
            }
            f.fallback(Gpu::default(),128);
        }
    }
    #[test]
    fn buffers_and_liveness() {
        for change in 0..12 {
            let mut f=Fixture::new();
            match change {
                0=>f.input.1-=1,
                1=>f.q.1-=1,
                2=>f.output[1].1-=1,
                3=>f.q.0=f.output[0].0,
                4=>f.aux[4].0=f.q.0,
                5=>f.dst.0=f.input.0,
                6=>f.pairs[3][1].as_mut().unwrap().data.0=f.q.0,
                7=>f.output[1]=f.output[0],
                8=>f.q.0=u64::MAX-15,
                9=>f.output[1].0=0,
                10=>f.q.0+=2,
                _=>f.input.0=f.q.0+f.q.1 as u64-16,
            }
            f.fallback(Gpu::default(),128);
        }
    }
    #[test]
    fn submission_failure_does_not_replay() {
        for fail in [Pack,Pair(2),Finish(3)] {
            let g=Gpu{fail:Some(fail),..Gpu::default()};
            assert!(Fixture::new().run(&g,128).is_err());
            let log=g.log.borrow();
            assert_eq!(log.last(),Some(&fail));
            assert!(!log.iter().any(|s|matches!(s,Ordinary(_))));
        }
    }
}
