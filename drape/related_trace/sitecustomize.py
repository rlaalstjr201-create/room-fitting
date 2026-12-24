"""Python loads this by itself at its start when this folder is on its path (related.run puts it there): it writes down every file of the project
that the program opens, one file of names for each program, at once and not at the end, so that a program that is killed has told too."""
import os
import sys


def watch(folder, root):
    seen, root = set(), os.path.normcase(os.path.abspath(root)) + os.sep

    def heard(event, args):
        if event != "open" or not isinstance(args[0], str):
            return
        path = os.path.abspath(args[0])
        if path in seen:
            return
        seen.add(path)
        if not os.path.normcase(path).startswith(root):
            return
        rel = path[len(root):].replace(os.sep, "/")
        if "/__pycache__/" in "/" + rel:      # a module read from its compiled copy
            folder_, name = ("/" + rel).split("/__pycache__/")
            rel = f"{folder_}/{name.split('.')[0]}.py".lstrip("/")
        os.write(out, (rel + "\n").encode())

    out = os.open(os.path.join(folder, str(os.getpid())), os.O_WRONLY | os.O_CREAT | os.O_APPEND)
    sys.addaudithook(heard)


if os.environ.get("RELATED_TRACE") and os.path.isdir(os.environ["RELATED_TRACE"]):
    watch(os.environ["RELATED_TRACE"], os.environ["RELATED_ROOT"])
