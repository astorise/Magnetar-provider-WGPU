//! Cross-platform WGPU (Vulkan/Metal/DX12) execution Provider for the
//! Magnetar local AI Runtime.
//!
//! **Status: real device discovery and standalone F32 `add` and experimental
//! `matmul` kernels.** Neither establishes a qualified model execution profile. See [`provider::WgpuProvider`]'s own module doc
//! comment and this crate's README for what that means, what remains
//! unimplemented, and why `wgpu` (rather than hand-written Metal FFI) is
//! this repository's real path to Apple Metal support.

mod kernels;
mod provider;

pub use kernels::MatmulError;
pub use provider::{AdapterClass, WgpuProvider, wgpu_provider_metadata};
