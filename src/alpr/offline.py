"""Disable Python network access before loading frozen local models."""
import os
import sys


def enable_offline():
    os.environ["YOLO_AUTOINSTALL"] = "false"

    def guard(event, args):
        if event in {"socket.connect", "socket.sendto", "socket.sendmsg", "socket.getaddrinfo",
                     "socket.gethostbyname"}:
            raise PermissionError("Network disabled during offline ALPR inference")

    sys.addaudithook(guard)
