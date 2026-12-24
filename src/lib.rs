//! Core types and adapters for the desktop computer-use server.

pub mod application;
pub mod backend;
pub mod control;
pub mod media;
pub mod platform;

pub mod server;

#[cfg(feature = "realtime")]
pub mod realtime;

#[cfg(windows)]
pub mod win32;
