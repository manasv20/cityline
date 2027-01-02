"""Test runs send nothing to Langfuse: an empty key set here wins over the one in .env."""

import os

os.environ.update(LANGFUSE_PUBLIC_KEY="", LANGFUSE_SECRET_KEY="")
