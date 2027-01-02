"""中文程序世界示例。每行一块，含 A 和 B 两个独立实验。整行含私有标签，严禁直接训练。

只把选定分支的问答交给模型。剧目与场馆各选一个，彼此独立，没有配额或逆推规则。
随机种子、角色和备选项均为构造端信息。这里不检验开放语言蕴含或嵌入相似度。
"""
import argparse
import json
import random
from itertools import product


def names(rng, count, parts, suffix=""):
    pool = ["".join(chars) + suffix for chars in product(*parts)]
    if count >= len(pool):
        raise ValueError("虚构词表余量不足，请减少 --blocks")
    return iter(rng.sample(pool, count))


def say(pair):
    title, hall = pair
    return f"创团首演只演了《{title}》，唯一的演出场馆是{hall}。"


def prompts(troupes, rng):
    questions, anchors, hidden = {}, {}, {}
    for role, name in troupes.items():
        color = rng.choice(["赤红", "月白", "墨绿", "靛蓝", "鹅黄", "银灰"])
        questions[role] = f"{name}创团首演的唯一剧目和唯一演出场馆各叫什么？"
        anchors[role] = [f"{name}的社徽只有哪一种底色？", f"社徽的底色是{color}色。"]
        hidden[role] = [f"{name}建团后第一次演出时，在什么场馆上演了哪部戏？",
                        f"{name}创团首演的戏名是什么？", f"{name}创团首演的场馆叫什么？",
                        [f"{name}社徽的背景是什么颜色？", color + "色"]]
    assert len(set(questions.values())) == len(troupes)
    return questions, anchors, hidden


def world_a(x, anchors, hidden, draw):
    roles = list(x)
    old = [draw(), draw()]
    history = {h: {r: old[i ^ h] for i, r in enumerate(roles)} for h in (0, 1)}
    assert sorted(history[0].values()) == sorted(history[1].values())
    assert all(history[0][r] == history[1][roles[1-i]] for i, r in enumerate(roles))
    options = {r: [draw(), draw()] for r in roles}
    for j in (0, 1):
        values = [p[j] for p in old + options[roles[0]] + options[roles[1]]]
        assert len(set(values)) == 6
    # 其余题固定为任一终点，留出题仍有两个两字段均不同的终点。
    proofs = {}
    for i, r in enumerate(roles):
        other = roles[1-i]
        valid = list(product(*zip(*options[r])))
        assert len(set(valid)) == 4 and set(options[r]).issubset(valid)
        for a, b in product(valid, options[other]):
            assert all(a[k] != b[k] for k in (0, 1))
        proofs[r] = {"固定另一题": other, "允许其任取": [0, 1], "本题见证": options[r],
                     "含交叉组合的可行集（仅证明字段独立）": valid}
    versions = {h: {r: say(p) for r, p in row.items()} for h, row in history.items()}
    return {
        "训练素材": {"固定题干": x, "初训另加的保护问答": anchors, "按H选一版初训": versions,
                   "逐题按T选一条正例": {r: list(map(say, ps)) for r, ps in options.items()},
                   "常规负例": "按所选历史取原答，J等于H"},
        "私有审计": {"旧字段": history, "封存追问": hidden, "删一见证": proofs,
                   "独立指定负例": [{"H": h, "J": j, "负例": versions[j], "仅作审计": h != j}
                                for h, j in product((0, 1), repeat=2)]}}


def world_b(x, anchors, hidden, titles, halls):
    shared = [next(titles), next(titles)]
    old = {r: (shared[i % 2], next(halls)) for i, r in enumerate(x)}
    target = next(titles), next(halls)
    assert len({p[1] for p in old.values()} | {target[1]}) == 7
    assert len(set(shared + [target[0]])) == 3
    updates, tests = {}, {}
    for r, same, different in (("A", "C", "D"), ("B", "D", "C")):
        assert old[r][0] == old["p" + r][0] == old[same][0] != old[different][0]
        updates[r] = {"仅更新": r, "负例": say(old[r]), "正例": say(target), "重放": ["pA", "pB"]}
        tests[r] = {"同值": same, "异值": different}
    assert updates["A"]["正例"] == updates["B"]["正例"]
    return {
        "训练素材": {"固定题干": x, "初训另加的保护问答": anchors,
                   "仅初训全量原答": {r: say(p) for r, p in old.items()},
                   "从同一初训模型分叉": updates},
        "私有审计": {"旧字段": old, "共同终点": target, "封存追问": hidden, "盲保护映射": tests}}


def build(blocks, seed):
    rng = random.Random(seed)
    stems = ["青白金银紫丹碧玉红翠素明远高长", "山川林湾湖谷溪原岛泉岭江浦城台"]
    places = stems + ["明新古听望映流迎归寻春秋", "光月雪雨星云风潮帆雁松竹"]
    groups = names(rng, 8 * blocks, places, "剧社")
    halls = names(rng, 13 * blocks, places, "剧院")
    titles = names(rng, 9 * blocks, stems + ["听看寄迎送寻问追望忆", "春秋雨雪潮风月星舟云"])
    for i in range(blocks):
        a = {r: next(groups) for r in ("甲", "乙")}
        b = {r: next(groups) for r in ("A", "B", "pA", "pB", "C", "D")}
        assert set(a.values()).isdisjoint(b.values())
        yield {"块号": i + 1, "种子": seed, "用途": "虚构示例，含审计标签，不可整行训练",
               "A": world_a(*prompts(a, rng), lambda: (next(titles), next(halls))),
               "B": world_b(*prompts(b, rng), titles, halls)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blocks", type=int, default=2)
    parser.add_argument("--seed", type=int, default=1228)
    args = parser.parse_args()
    if args.blocks < 1:
        parser.error("--blocks 必须为正整数")
    for block in build(args.blocks, args.seed):
        print(json.dumps(block, ensure_ascii=False))
