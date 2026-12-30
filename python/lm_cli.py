"""Train, restore and sample a BGM1 count model."""
import re
import sys
from bigram import Model, MAX_MODEL

USAGE = ("Usage: lm train VOCAB | resume MODEL | evaluate MODEL | greedy MODEL ID | "
         "generate MODEL ID STEPS SEED\n"
         "train/resume: read LF-delimited ID documents and write binary BGM1.")


def number(s, limit):
    if not re.fullmatch(r"0|[1-9][0-9]{0,9}", s) or int(s) > limit:
        raise ValueError("invalid integer argument")
    return int(s)


def transitions(stream, vocab):
    last = token = None
    while block := stream.read(65536):
        for byte in block:
            if 48 <= byte <= 57:
                if token == 0:
                    raise ValueError("leading zero")
                token = (token or 0) * 10 + byte - 48
                if token >= vocab:
                    raise ValueError("ID outside vocabulary")
                continue
            if byte != 32 and not 9 <= byte <= 13:
                raise ValueError("malformed ID stream")
            if token is not None:
                if last is not None:
                    yield last, token
                last, token = token, None
            if byte == 10:
                last = None
    if last is not None and token is not None:
        yield last, token


def run(args):
    if args == ["--help"]:
        print(USAGE)
        return
    sizes = {"train": 2, "resume": 2, "evaluate": 2, "greedy": 3, "generate": 5}
    if not args or len(args) != sizes.get(args[0]):
        raise ValueError(USAGE)
    op = args[0]
    if op == "train":
        model = Model(number(args[1], 512))
    else:
        with open(args[1], "rb") as f:
            model = Model.load(f.read(MAX_MODEL + 1))
    if op in ("train", "resume"):
        for a, b in transitions(sys.stdin.buffer, model.vocab):
            model.observe(a, b)
        sys.stdout.buffer.write(model.dump())
    elif op == "evaluate":
        total = correction = 0.0
        count = 0
        for a, b in transitions(sys.stdin.buffer, model.vocab):
            if count == 1 << 53:
                raise ValueError("evaluation limit exceeded")
            adjusted = model.loss(a, b) - correction
            updated = total + adjusted
            correction = (updated - total) - adjusted
            total = updated
            count += 1
        if not count:
            raise ValueError("evaluation requires a transition")
        print(format(total / count, ".17g"))
    else:
        token = number(args[2], model.vocab - 1)
        if op == "greedy":
            print(model.greedy(token))
            return
        steps = number(args[3], 65536)
        state = number(args[4], 0xFFFFFFFF)
        for i in range(steps):
            token, state = model.sample(token, state)
            sys.stdout.buffer.write((b" " if i else b"") + str(token).encode())
        sys.stdout.buffer.write(b"\n")


if __name__ == "__main__":
    try:
        run(sys.argv[1:])
        sys.stdout.flush()
    except (ValueError, OverflowError) as exc:
        print(exc, file=sys.stderr)
        sys.exit(2)
    except (OSError, MemoryError) as exc:
        print(f"I/O or allocation failure ({exc})", file=sys.stderr)
        try:
            sys.stdout.buffer.close()
        except OSError:
            pass
        sys.exit(1)
