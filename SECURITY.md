# Security Policy

## Reporting a Vulnerability

If you discover a security vulnerability in **CreatorOS** (for example, path traversal in the Local Studio server, command injection in subprocess/FFmpeg wrappers, or accidental credential exposure), please **do not** open a public issue.

Instead, please report it privately using **GitHub Private Vulnerability Reporting** (`Security` tab → `Report a vulnerability`) on [pushp314/CreatorOS](https://github.com/pushp314/CreatorOS/security).

Please include:
- A brief description of the issue and its potential impact.
- Steps to reproduce or a proof of concept.
- Your macOS/Python environment version (if relevant).

## Security Best Practices for Users

- **Local Studio binding:** CreatorOS Local Studio is designed to run locally on `127.0.0.1:7860`. Avoid exposing it directly to the public internet without authentication and a reverse proxy.
- **Optional Kaggle credentials:** If you use Level 2 cloud lip-sync, store your token locally at `~/.kaggle/access_token` with `chmod 600 ~/.kaggle/access_token`. **Never commit `kaggle.json`, `kaggle.txt`, `access_token`, or `.env` files to Git.**
- **Third-party models:** Only download model weights from trusted repositories and review their licenses in `creatoros/THIRD_PARTY_NOTICES.md`.
