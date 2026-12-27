# Security and responsible reporting

VisionFlow is currently a public engineering showcase. A production security
assessment, support policy and long-term maintenance SLA have not been established.

## Deployment precautions

- Keep the demo on localhost. For shared access, create named users and configure
  a TLS reverse proxy on a controlled network. Do not expose RTSP endpoints or
  the service directly to an untrusted network.
- Restrict camera and alert destinations to approved hosts; protect the workspace
  and backups, which may contain sensitive video, event records and camera credentials.
- Configure retention and access according to the authorized use of the footage.
- Use only authorized footage and model artifacts. Review
  [third-party terms](THIRD_PARTY.md) before deployment.

See the [platform guide](PLATFORM.md) for configuration and current limitations.

## Reporting

Do not post exploitable vulnerability details, credentials, private footage or
customer information in a public issue. If GitHub private vulnerability reporting
is available under the repository's Security tab, use it. Otherwise contact the
[maintainer](https://github.com/thatAverageGuy) privately via an available
contact channel and share a minimal, sanitized reproduction.
