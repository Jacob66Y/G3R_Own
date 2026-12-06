"""Only managed G3R child processes inherit the bucket-access guard."""
import os
if os.environ.get("G3R_MANAGED_RUN") == "1":
    from g3r.storage.safety import install_guard
    install_guard()
