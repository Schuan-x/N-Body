"""N-Body 粒子引力沙盒入口。

左键点击创建粒子；粒子之间只有引力，靠近时会互相穿过。
"""

from game import Game


def main():
    Game().run()


if __name__ == "__main__":
    main()
