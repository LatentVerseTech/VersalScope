"""Export the selected robustness definition and existing RGB; no simulation."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[3]
CAMERAS = ("cam_global", "cam_head", "cam_left_wrist", "cam_right_wrist")
ZH = {
    "r4-v2-object-color-o01": "抓起红色方块，并在桌面上方稳定持有；其他物体留在原处。",
    "r4-gx-car-carry-inside": "抓起玩具车，放进打开的箱子，松爪后让车静止；箱子保持直立、留在原处。",
    "r4-gx-t-push": "沿桌面推转 T 形块，与灰色 T 形垫对齐，最后平放并脱离夹爪；不要抓取或抬起。",
    "r4-v2-b07": "关闭当前打开的蛋盒盖。",
    "r4-ax-red-left-hold": "用夹爪按住左侧红色按钮，不松开；其他按钮保持抬起。",
    "r4-bv-insert-key": "把钥匙插入锁孔。",
    "r4-v2-b05": "把靠机器人左臂一侧的衣袖折到衣服胸前；不要求松开衣袖。",
    "scene-rigid-tower-bimanual-board-hold": "抬起两块木板中较长的一块，最终双夹爪共同持有同一块板、离开桌面；另一块板和所有积木留在原处。",
    "r4-bv-insert-charger": "把充电器插入插排中间的插孔。",
    "r4-bv-strike-leftmost": "用木槌敲击木琴最左侧的琴键，然后抬开木槌。",
    "r4-bv-peg-piece": "将与最高柱子匹配的四块散件中最左侧的一块套到该柱上并松手；左右以机器人视角为准。",
    "r4-bv-moving-target": "抓起传送带上与板上可见图片相匹配的物体，并保持抓持。",
    "r4-bv-pour-balls": "把杯中的全部球倒入花瓶，持续持杯，直到球在花瓶内落稳。",
    "r5-stack-colored-blocks": "把蓝色积木叠到红色积木上并松手，绿色积木保持原位。",
    "r4-gx-select-largest": "只在五个同款、不同大小的物体中选择，抓起其中最大的一件并保持在桌面上方，其余四件保持原位。",
    "scene-synthesis-coin-remove-holder": "右夹爪从支架取出硬币，并在支架上方保持稳定抓持；其他物体保持原位。",
    "scene-rigid-straightedge-align-one-block": "拿起条纹长直尺，用它沿桌面向后推动原本位于中间的积木，使其与右侧积木对齐，并仍处于另外两块之间。不要抓起或抬起该积木；其他积木保持原位，直尺保持抓持。",
    "scene-precision-pen-insert": "把桌面最右侧的笔笔尖朝下插入直立笔筒，并松手让笔留在筒内；左右以机器人视角为准。",
    "scene-precision-coin-insert": "从支架取出硬币，投入存钱罐的槽口，让它落稳在罐内。",
    "scene-precision-toolbox-hammer-store": "把锤子放入工具箱中与其匹配的凹槽，松手后让它稳定放置。",
    "scene-precision-mug-inverted": "将桌面最左侧的杯子翻转为杯口朝下，松手后让它以杯沿稳定支撑在桌上；左右以机器人视角为准。",
    "scene-native-headset-hang": "拿起耳机，将它挂在耳机架上，然后松手。",
    "scene-native-laptop-close": "推合当前打开的笔记本电脑屏幕。",
    "scene-native-toast-pick-slice": "从面包架取出最左侧的面包片并保持抓持；左右以机器人视角为准。",
    "scene-natural-keyboard-push-frame": "沿桌面把键盘推到键盘位置标记上，不抓取或抬起；松开后让键盘按键朝上、静止放置。",
    "scene-dynamic-language-red-to-black": "拿起红色瓶子，把其中几乎全部液体倒入黑色碗，然后持瓶恢复直立、不松手；黑色碗保持原位。",
    "scene-precision-nut-on-bolt": "把蓝色六角螺母套到蓝色固定螺栓上并松手，让螺母稳定停留。",
    "native-stage-mug-after-0": "把桌面上剩余杯子中最左侧的一只，以杯柄挂到左上方挂钩并松手；左右以机器人视角为准，前方为靠近机器人一侧。",
    "scene-mode-tube-roll-beside-stand": "沿桌面滚动最左侧的散放试管，使它停在试管架右侧，不拿起试管。",
    "collection-dustpan-gather-without-broom": "用簸箕收集桌面上的全部小方块，不逐个抓取；允许空闲夹爪引导。扫帚留在原位、不使用，最后持装有方块的簸箕离开桌面。",
    "collection-dustpan-gather-without-broom-random": "用簸箕收集揉皱的纸团、玩具砖和桌面上的全部耳塞式耳机，不逐个抓取；允许空闲夹爪引导。扫帚留在原位、不使用，最后持装有物体的簸箕离开桌面。",
    "cloth-operation-cloth-dual-cuff-lift": "左夹爪抬起机器人左侧的袖口，右夹爪抬起右侧袖口；两袖口分别在衣服各自一侧保持悬空抓持，不向内折叠。",
    "contact-holder-tip-without-grasp": "把直立的空笔筒推倒，使其侧躺在桌面上；不抓取或拿起笔筒。",
    "r4-gx-t-carry": "抓起并抬离桌面的 T 形块，搬到灰色 T 形垫上，位置和朝向都对齐；松手后平放。",
    "r4-gx-cup-sideways": "抓起最左侧的杯子，侧放在红色积木靠机器人一侧的桌面上，松手放稳；不要盖住任何积木。",
    "r5-largest-object-sideways": "在五个同款不同大小的物体中，抓起最大的一件，将它侧放并松手；其余四件保持原位。",
    "r4-bv-v2-b03": "将已持有的碗叠到桌面剩余碗中最左侧的一只上，松手放稳，两只碗均开口朝上。",
    "r4-bv-v2-b06": "用左夹爪已持有的扫帚，把簸箕入口外的目标物扫入簸箕，保持持有扫帚。",
    "r4-v2-b02": "左臂将已持试管插入试管架前排最右侧的孔并松手；架子保持不动，前方为靠机器人一侧。",
    "r4-v2-g03": "左夹爪将已握住且仍插在架内的试管竖直拔出，底部完全高于架顶后保持直立抓持；不横移，架子留在原位。",
    "r4-v2-g07": "将正在向杯中倾倒的瓶子转回直立，停止液体流出并保持抓持；杯子留在原位。",
    "r4-v2-g11": "将左夹爪已持有的扫帚交给右夹爪，随后左爪松开，右爪稳定持有扫帚离开桌面。",
    "r4-v2-g13": "把当前闭合的蛋盒盖完全打开并保持打开，盒底不动；不需要拿蛋、装蛋或重新关盖。",
    "r4-v2-g14": "左臂抓起并持有最左侧的倒扣杯，让下面的积木露出并留在原处；其他杯子和积木保持原位。",
    "r4-bv-turn-key": "从上方看，顺时针转动已插入的钥匙，不将它拔出；最后钥匙保持插入并停在转后位置。",
    "scene-v1-mouse-on-pad": "抓起鼠标，放到鼠标垫上，松手并让它稳定放置。",
    "scene-rigid-number-reverse-order": "抓起数字 2，放到数字 4 的左侧并松手放稳；数字 4 和其他数字保持原位。",
    "scene-rigid-textured-block-stack": "将最右侧的积木叠到原本位于中间的积木上，松手形成稳定叠放；其余积木保持原位。",
    "scene-rigid-swap-block-to-empty": "把中间垫上的积木抓起，放到右侧空垫上并松手；另一积木保持原位。",
    "scene-rigid-swap-t-stack": "抓起左侧 T 形块，平放在另一 T 形块上并松手；下方 T 形块保持原位。",
    "scene-rigid-tic-place-center": "把最左侧 O 形棋子放入棋盘中央空格，松手平放；其他 O 形棋子保持原位。",
    "scene-rigid-tile-reveal-stack-top": "把左侧较近小牌堆的顶牌翻成印字面朝上，放回同一张下层牌上并松手；下层牌保持原位。",
    "scene-rigid-equation-place-symbol": "把桌面散放的数字 1 放到算式最右端数字 2 左侧的空垫上，松手平放；其他符号保持原位。",
    "scene-rigid-language-stack": "将蓝色积木叠到黄色积木上并松手；黄色和绿色积木保持原位。",
    "scene-rigid-category-basket": "将最左侧运动相机放进三个篮筐中间的篮筐，松手放稳；其他散放物体保持原位。",
    "scene-rigid-language-watch-middle-basket": "将最左侧手表放进三个篮筐中间的篮筐，松手放稳；其他散放物体保持原位。",
    "scene-dynamic-imitate-phone-left-basket": "抓起两部手机中较近的一部，放进机器人左侧篮筐，松手放稳。",
    "scene-natural-general-whisk-place-left": "抓起搅拌器，移到机器人视角下桌面的左侧，松手放在桌上。",
    "scene-natural-liquid-cup-beside-bottle": "把空接液杯移到瓶子紧邻左侧的桌面上，松手放稳；左右以机器人视角为准。",
    "scene-dynamic-bowls-invert-one": "抓起最靠机器人右臂的碗，翻转为开口朝下，放到桌面上并松手放稳。",
    "scene-natural-conveyor-phone-pick": "等待手机进入工作区，将它从传送带上抓起并保持抓持。",
    "scene-precision-egg-insert": "把篮筐前左侧的鸡蛋放进打开且直立蛋盒的前左格并松手；前方为靠机器人一侧。",
    "scene-native-toast-insert-slice": "把架中最左侧面包片竖直插入烤面包机左侧槽口，松手留在槽内；左右以机器人视角为准。",
    "scene-precision-both-red-hold": "将两个红色按钮同时按下并保持到结束，蓝色按钮始终抬起。",
    "scene-dynamic-cloth-left-sleeve-lift": "左夹爪夹住伸展的左袖口并抬离桌面，结束时仍闭爪持有该袖口。",
    "scene-natural-balls-cup-reposition": "将装有球的杯子移到花瓶左侧桌面上并松手，全部球留在杯内，不倾倒或洒落。",
    "native-middle-held-holder-insert-pen": "右手持续持有直立笔筒，左手拿起桌面最右侧的笔，笔尖朝下插入筒内并松手。",
    "scene-reverse-mug-unhook": "抓住唯一挂在架上的杯子，将杯柄脱离挂钩并移离架子，保持抓持。",
    "scene-reverse-peg-remove-piece": "抓住唯一已套在柱上的套件，将它拔离柱子并移离底板，保持抓持。",
    "scene-reverse-unpack-shoe": "把打开箱子里的鞋完全取出，移离箱子并保持抓持。",
    "repurpose-desk-mouse-underside": "抓起鼠标并翻转为底面朝上，保持持有且离开桌面，露出底面。",
    "cloth-operation-cloth-cuff-handover": "右夹爪接住左夹爪正持有的同一袖口，再松开左爪；结束时右爪持该袖口离开桌面，不换到另一袖口。",
    "tool-operation-block-tool-press-release": "抓起中间木垫上的积木，用它按下按钮后抬开；按钮恢复抬起，积木始终保持抓持。",
    "tool-operation-block-tool-push-to-mat": "用左侧木垫上的积木作推具，把中间积木推到右侧空垫上；不抓起被推积木，结束时仍持推具且与另一积木分离。",
    "charger-operations-charger-unplug": "拔出插排中间插孔内的充电器，使插脚完全脱离，并保持抓持、移离插排。",
    "contact-recover-lying-bottle-upright-held": "抓起侧躺的红花标签白瓶，转为瓶盖朝上并直立持有，不丢入桶中。",
    "recover-release-left-red": "解除夹爪对最左侧红橙色按钮的按压，让它完全抬起；不要求再执行数字卡上的动作。",
    "choice-recover-bottle-upright-table": "抓起侧躺的红花标签白瓶，将它直立放在桶右侧的桌面上并松手；不放进桶内。",
    "choice-keyboard-bimanual-squeeze": "双夹爪抵住键盘相对的外侧，向内施压共同抬起并保持悬空；不使用任何单个夹爪的两指夹住键盘。",
    "choice-headphones-under-support-lift": "从耳机下方托起并保持离开桌面，不用两指夹取。",
    "choice-coin-push-out-holder": "直接推或拨出支架中的硬币，让它落在支架靠机器人一侧的桌面上；不用两指夹取，不放入存钱罐。",
    "assembly-loaded-box-empty-table": "拿起装有玩具车、鞋和锤子的箱子，将三件物体倒到桌面上并留在箱外；保持持有空箱，不逐个抓取物体。",
    "r4-v2-b08": "左夹爪将已持有的倒扣杯放到红色积木上方，下降并松手，使杯子盖住红块；其他杯子和积木保持原位。",
    "native-middle-held-mallet-key-0": "用已持有的木槌敲击从左数第一根琴键，再抬开木槌，始终保持抓持。",
    "native-middle-held-balls-pour": "将已持有的含球杯移到花瓶上方，把全部球倒入并落稳在花瓶内，保持持杯。",
    "r4-v2-g08": "将已持有的含液瓶直立放到桌面并松手放稳，液体留在瓶内，不向杯中倾倒；杯子保持原位。",
    "native-middle-held-coin-insert": "将已持有的硬币对准存钱罐槽口，松手让它通过槽口落入罐内。",
    "scene-reverse-toolbox-hammer-remove": "从工具箱的形状凹槽中取出锤子，移离工具箱并保持抓持。",
    "recovery-pen-out-of-holder": "右手持续持有笔筒，左手取出筒内唯一的笔，放到笔筒靠机器人一侧的桌面上并松手。",
    "headset-removal-unhook": "抓住架上的耳机，将它抬离支撑并移开，保持抓持。",
    "scene-reverse-laptop-open": "抬起闭合笔记本屏幕的前缘，将电脑打开并让屏幕保持抬起。",
    "native-middle-held-toast-insert": "把已持面包片竖直插入烤面包机左槽并松手，让它留在槽内；左右以机器人视角为准。",
    "native-stage-official-pour-pair-1": "拿起紫色瓶，将其中几乎全部液体倒入黑色碗，随后持瓶回正；接液碗保持原位，之前已装液的碗保留其液体。",
    "scene-reverse-nut-remove-bolt": "抓住已经套在螺栓上的螺母，将它抬离螺栓并移开，保持抓持。",
    "recovery-digit-middle-pad": "把最左侧圆木垫上的数字 9 移到中间圆木垫，松手放稳；不选择桌面上的散放数字。",
    "repurpose-block-stack-push-top-off": "用夹爪直接将上层积木从下层积木上推落到桌面，不抓取；结束时两块积木分离并放在桌上。",
    "handheld-egg-holder-pour-basket": "拿起装有四枚鸡蛋的蛋盒，把鸡蛋全部倒入空编织篮并落稳；不逐个抓蛋，最后持空蛋盒离开桌面。",
    "native-stage-last-block-stack_blocks_by_language": "抓起仍单独放置的积木，叠到现有积木堆顶部并松手，形成稳定的三层积木堆。",
    "native-stage-sort-classify_objects-1-0": "把桌面最左侧运动相机放入中间篮筐并松手；之前已分拣的物体继续留在各自篮筐内。",
    "r4-v2-g15": "左夹爪将已持物体放入最左侧篮筐并松手放稳；其他物体保持原位。",
    "r4-v2-b04": "将已持瓶移到空杯上方，把几乎全部液体倒入杯中并保持持瓶；杯子不动，完成后不要求回正或放下瓶子。",
    "r4-v2-g05": "右夹爪取走两只叠放碗中的上层碗，持有并保持与下层碗分离；其余碗留在原位，不放下取出的碗。",
    "native-stage-close-filled-egg-holder": "关闭装有四枚鸡蛋的蛋盒盖，全部鸡蛋留在盒内各自格中。",
    "r4-bv-v2-g09": "将已持有的左袖向衣身外侧展开，下降到桌面并松手，让衣袖保持展开。",
    "choice-held-balls-cup-change-hand": "左夹爪接住右夹爪已持有的含球杯，再松开右爪，最后仅左爪持杯离开桌面；全部球始终留在杯内。",
    "native-middle-held-mug-hang": "把已持杯的杯柄挂到杯架左上方挂钩并松手，稳定悬挂；左右以机器人视角为准。",
    "recover-straightedge-release-table": "让近桌面且仍被夹持的条纹长尺放稳在桌上，双爪完全松开以便再次抓取；无需移动积木。",
    "native-stage-held-bottle-handover": "右夹爪接住左夹爪已持有的瓶子，再松开左爪；始终保持瓶子离开桌面，最后右爪持有同一只瓶子。",
    "scene-reverse-tower-remove-board": "取下塔顶两个支撑块上的较短木板并持有，保持下层木板和所有支撑块站立。",
}


def read(path):
    return json.loads(path.read_text())


def export(collection):
    manifest = read(collection / "collection.json")
    public = collection / "preview"
    public.mkdir(parents=True, exist_ok=True)
    source_preview = Path(manifest["source_release"]) / "preview"
    source_media = read(source_preview / "scene_media.json")
    subset = manifest['selection'].get('source_selection')
    task_conditions = {row['case_id'].rsplit('-', 1)[0]: row
                       for row in manifest['selection'].get('task_conditions', [])}

    def copy(source, relative):
        target = public / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        return str(relative)

    tasks, samples, episode_counts, pending_counts = [], {}, {}, {}
    models = []
    for selected in manifest["selection"]["modules"]:
        name = f"m{selected['module']:03d}"
        jobs = read(collection / name / "job_plan.json")
        blocked = read(collection / name / "suite.json")["robustness"]["blocked"]
        for row in blocked:
            key = row["condition"]
            pending_counts[key] = pending_counts.get(key, 0) + row["planned_episodes"]
        models.extend(job["model"] for job in jobs)
        for job in jobs:
            condition = job["case"]["evaluation_condition"]
            key = condition["name"]
            episode_counts[key] = episode_counts.get(key, 0) + len(job["layouts"])
            for layout in job["layouts"]:
                identity = f"{job['seed']}:{layout}"
                samples.setdefault(key, {})[identity] = dict(
                    deltas=condition["camera_deltas"][identity],
                    optics=condition.get("camera_optics", {}).get(identity, {}))
        for family, title in zip(selected["families"], selected["operations"]):
            source_ids = (family + "-concise", family + "-detailed")
            family_jobs = [job for job in jobs if
                job["case"]["evaluation_condition"]["source_case_id"] in source_ids]
            own = [job for job in jobs if
                   job["case"]["evaluation_condition"]["source_case_id"] in source_ids
                   and job["case"]["evaluation_condition"]["name"] == "baseline"
                   and job["model"] == "16datasets"]
            variants = {}
            for job in own:
                card = job["case"]
                for layout in job["layouts"]:
                    item = variants.setdefault((job["seed"], layout), dict(
                        seed=job["seed"], layout=layout, captions={},
                        image=None, source_note="尚无该布局的初态图"))
                    track = card["instruction_track"]
                    item["captions"][track] = card["caption"]
                    if family=='choice-held-balls-cup-change-hand':
                        giver='left' if 'from its left gripper' in card['caption'] or 'held by the left gripper' in card['caption'] else 'right'
                        a,b=('左','右') if giver=='left' else ('右','左')
                        item['instruction_zh']=f'{b}夹爪接住{a}夹爪已持有的含球杯，再松开{a}爪，最后仅{b}爪持杯离开桌面；全部球始终留在杯内。'
                    media = source_media.get(f"case:{family}-{track}:{job['seed']}:{layout}", {})
                    if item["image"] is None and media.get("image"):
                        source = source_preview / media["image"]
                        if source.is_file():
                            item["image"] = copy(source, Path("media/tasks") /
                                f"{family}-s{job['seed']}-l{layout}{source.suffix}")
                            item["source_note"] = "源 X5 接手初态 · 不代表新本体初态或本轮评测结果"
                            item["source_revision"] = media.get("source_revision")
            condition_counts = {key: dict(compiled=0, pending=0) for key in manifest["conditions"]}
            for job in family_jobs:
                condition_counts[job["case"]["evaluation_condition"]["name"]]["compiled"] += len(job["layouts"])
            for row in blocked:
                if row["source_case"] in source_ids:
                    condition_counts[row["condition"]]["pending"] += row["planned_episodes"]
            standard_family = family.removesuffix("-random").replace("scene-rigid-random-", "scene-rigid-")
            start_kind = own[0]["case"]["initialization"]["kind"]
            tasks.append(dict(id=family, title=title, task=own[0]["task"],
                scene="random" if own[0]["task"].endswith("_random") else "standard",
                instruction_zh=title if subset else ZH.get(family, ZH.get(standard_family)),
                split=task_conditions.get(family, {}).get('split'),
                mode=task_conditions.get(family, {}).get('mode'),
                start_kind=start_kind,
                start_note=manifest["selection"].get("prepared_starts", {}).get(family,
                    manifest["selection"].get("prepared_starts", {}).get(standard_family,
                    "保留源场景 reset 与物体布局，使用各本体自己的关节初态、EEF／夹爪和相机配置。")),
                condition_counts=condition_counts,
                control_steps=own[0]["case"]["control_steps"],
                variants=[variants[key] for key in sorted(variants)]))

    # Keep original images and their identities. Historical layouts are never
    # presented as matching the newly rendered Tianji layout.
    scene_dir = ROOT / "docs/robustness-preview"
    historical = read(scene_dir / "scene-data.json")["snapshots"]
    scenes = []
    for row in historical:
        if row["condition"] not in manifest['conditions']:
            continue
        images = {camera: copy(scene_dir / row["images"][camera],
            Path("media/scenes") / row["condition"] / f"{camera}.jpg") for camera in CAMERAS}
        scenes.append(dict(condition=row["condition"], task=row["task"], seed=row["seed"],
            layout=row["layout"], images=images, historical=True,
            captured="2026-10-09" if row["condition"] in ("baseline", "head-mild", "wrist-mild") else "2026-10-10",
            note="历史安装预览；不作为当前精选集的可达性或任务成绩。"))
    tianji_dir = ROOT / "outputs/robustness_scene_preview/tianji-materials-ready-20261021-v2"
    tianji = read(tianji_dir / "manifest.json")
    row = tianji["snapshots"][0]
    images = {camera: copy(tianji_dir / row["directory"] / row["images"][camera],
        Path("media/scenes/tianji-materials-ready") / f"{camera}.jpg") for camera in CAMERAS}
    scenes.append(dict(condition="tianji-marvin", task=tianji["task"], seed=tianji["seed"],
        layout=tianji["layout"], images=images, historical=True, captured="2026-10-21",
        note="历史安装图；不表示新版精选题的初态已形成或已完成任务。"))
    from versalscope.tianji_description import description
    installation = description()
    payload = dict(
        updated=datetime.now(timezone.utc).isoformat(), source_release=Path(manifest["source_release"]).name,
        source_subset=manifest['selection'].get('name'),
        subset_revision=manifest['selection'].get('subset_revision'),
        caption_tracks=manifest['selection']['caption_tracks'],
        models=sorted(set(models)), conditions=manifest["conditions"], episode_counts=episode_counts,
        pending_counts=pending_counts,
        compiled_episodes=manifest["compiled_episodes"],
        planned_episodes=manifest["planned_episodes"], tasks=tasks, scenes=scenes, samples=samples,
        coverage=dict(standard_tasks=sum(t["scene"] == "standard" for t in tasks),
            random_tasks=sum(t["scene"] == "random" for t in tasks),
            base_scenes=len({t["task"].removesuffix("_random") for t in tasks}),
            native_reset_tasks=sum(t["start_kind"] == "native_reset" for t in tasks),
            prepared_tasks=sum(t["start_kind"] != "native_reset" for t in tasks),
            task_layouts=sum(len(t["variants"]) for t in tasks),
            caption_episodes=sum(len(v["captions"]) for t in tasks for v in t["variants"])),
        has_execution_records=any((collection / module["name"] / "jobs").exists()
                                  for module in manifest["modules"]),
        tianji=dict(home=installation["home"], anchor=installation["world_anchor_xyz_wxyz"],
            arm_dof=7, gripper="Marvin 直板平行夹爪", factory_calibrated=False))
    (public / "data.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    copy(ROOT / "docs/robustness-preview/selected.html", Path("index.html"))
    return public


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collection", type=Path, required=True)
    args = parser.parse_args()
    print(export(args.collection.resolve()))
