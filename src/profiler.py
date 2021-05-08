#! /usr/bin/env python

# Python Imports
import cProfile
import pstats

# Local Imports
import Main


def main():
    """ Performs a profile of the main FFR code."""

    profile = cProfile.Profile()
    profile.runcall(Main.main)
    ps = pstats.Stats(profile)
    ps.sort_stats("cumtime")
    ps.print_stats(0.1)


if __name__ == "__main__":

    main()
