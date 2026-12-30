CC ?= cc
CXX ?= c++
CFLAGS ?= -O2
CXXFLAGS ?= -O2
PYTHON ?= python3
WARN = -Wall -Wextra -Wpedantic -Wconversion -Werror
SAN = -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -no-pie
PROGRAMS = build/lm-c build/lm-cpp

.PHONY: all test bench sanitize clean
all: $(PROGRAMS)
build:
	mkdir -p build
build/lm-c: c/bigram.h c/bigram.c c/main.c common/driver.h | build
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARN) -std=c11 c/main.c c/bigram.c $(LDFLAGS) -lm -o $@
build/lm-cpp: cpp/bigram.hpp cpp/main.cpp common/driver.h | build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(WARN) -std=c++17 cpp/main.cpp $(LDFLAGS) -o $@
test: all
	$(PYTHON) tests/check.py
bench: all
	$(PYTHON) tests/check.py --bench
sanitize:
	$(MAKE) clean
	$(MAKE) CFLAGS="$(SAN)" CXXFLAGS="$(SAN)" test
	$(MAKE) clean
clean:
	$(RM) $(PROGRAMS)
