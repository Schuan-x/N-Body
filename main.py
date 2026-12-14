"""Entry point for the N-Body gravity sandbox.

Left-click to create particles; particles interact only through gravity
and pass through one another at close range.
"""

from game import Game


def main():
    Game().run()


if __name__ == "__main__":
    main()
