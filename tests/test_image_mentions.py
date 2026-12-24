"""Which images of a conversation a question speaks of (rwkvserve.inference.image_mentions), CPU, no model."""
import pytest

from rwkvserve.inference.image_mentions import LATEST, SEVERAL, mentions, spoken_of

NAMED = [
    ("In the second screenshot, what is the total?", [2]), ("What does the first image show?", [1]), ("Read the 3rd attached picture.", [3]),
    ("image 2: what is the title?", [2]), ("Look at screenshot #4 again", [4]), ("About picture no. 3: who is it?", [3]),
    ("What is in image two?", [2]), ("Is the dog in the first photo also in the third photo?", [1, 3]), ("(Image 1)", [1]),
    ("In the third picture I sent: how many cats?", [3]), ("Compare the first and the third screenshot.", [1, 3]),
    ("What do the first, 2nd and fourth attached images share?", [1, 2, 4]), ("Images 1, 2 and 4: which is the odd one out?", [1, 2, 4]),
    ("In the second image: what is the difference between 2019 and 2020?", [2]),
    ("What is the difference between 2019 and 2020 in the second image?", [2]), ("What changed from March to May in image 3?", [3]),
    ("What does the logo look like in the second image?", [2]), ("Look at the second image. What does this image show?", [2]),
    ("第一张图里写了什么？", [1]), ("第2张截图的报错是什么", [2]), ("看第三张。标题是什么？", [3]), ("第 二 张 图片 里 有 几 个 人", [2]),
    ("第一个截图里的按钮", [1]), ("第一张图和第三张图的合计分别是多少", [1, 3]), ("第10张照片", [10]), ("第二张图里和去年相比涨了多少", [2]),
    ("看第3张图。这张图里有什么", [3])]
MORE = [
    "Compare both images.", "What changed between the two screenshots?", "Which image shows a cat?", "And in the other picture?",
    "What was the total in the previous screenshot?", "the first two images", "Are all the pictures from the same place?",
    "What did the image I sent earlier say?", "In the picture from before, who is it?", "Is it the same as the one before?", "the images",
    "last three photos", "What do the first to third screenshots share?", "How does it differ from the first screenshot?",
    "Compare this with the first screenshot.", "What changed since the first screenshot?", "Is it the same as in the first image?",
    "Is the total higher than in the second image?", "Does the first screenshot have more rows than this one?",
    "Is the dog in the first photo bigger than in the others? The others are cats.", "The first image and the last image: any difference?",
    "这两张图有什么区别？", "哪张图里有猫？", "哪一张是最新的", "之前那张截图里的金额", "前面发的图写了什么", "上一张图的标题", "刚才的照片里有几个人",
    "所有截图里一共几个报错", "和之前相比有什么变化？", "另一张图呢", "前两张里谁更高", "这几张图按时间排一下", "两张截图之间差在哪", "上一张呢？", "最后两张",
    "和第一张图相比有什么变化", "第一张图和这张有什么区别", "比第一张图多了什么", "第一张图和最后一张图差在哪"]
LAST = ["The last image: what is it?", "In the latest screenshot, is it still there?", "What does the current picture show?", "In the last attached photo",
        "最后一张图写了什么", "看最新的截图", "最后一张呢", "当前这张截图的标题"]
NONE = [
    "And the total?", "What is the second item?", "What is in the image?", "What does this screenshot say?", "How many people are there?",
    "What is the second chart on the page?", "What is the value in the first row?", "What is the image size, 2048x1024?", "Is it 1st or 2nd place?",
    "Picture yourself here", "Figure 2 shows what?", "The first picturesque village", "image 50% smaller", "Describe the picture.", "What is on page 2?",
    "What does the last line say?", "And the last one?", "",
    "这张图里有什么？", "合计是多少", "第二行写了什么", "图2所示的结构是什么", "哪个图标是保存", "第二张表的合计", "第三个按钮是什么", "图中第二个人",
    "图表里第一季度是多少", "第一页写了什么", "第二个图标是什么", "图里最早的年份是哪年", "上面写了什么", "之前的价格是多少", "两个人在做什么", "最后一张椅子是什么颜色"]


@pytest.mark.parametrize("text,want", NAMED)
def test_named_by_number(text, want):
    assert mentions(text) == want


@pytest.mark.parametrize("text", MORE)
def test_several_or_earlier_ones(text):
    assert mentions(text) == SEVERAL


@pytest.mark.parametrize("text", LAST)
def test_the_last_one(text):
    assert mentions(text) == LATEST


@pytest.mark.parametrize("text", NONE)
def test_says_nothing_about_which(text):
    assert mentions(text) is None


def test_results_of_functions_and_long_texts():
    """What a function returned is not the user's; of a long text its beginning and its end count."""
    result = "<tool_response>\nfound 3 images, image 2 of 5\n</tool_response>"
    assert mentions(result) is None and mentions(result + "\nWhat does the first image say?") == [1]
    assert mentions("<tool_response>\nimage 2") is None and mentions("Function output:\nimage 2 of 5") is None
    log = "no such file: compare both images\n" * 100
    assert mentions(log) == SEVERAL and mentions("x\n" * 400 + log + "y\n" * 400) is None
    assert mentions("In the second image, where is this from?\n" + "x\n" * 2000) == [2]


def test_a_conversation_stays_with_the_image_it_speaks_of():
    assert spoken_of([]) is spoken_of(["And the tax?", ""]) is spoken_of(["And the tax?"]) is None
    assert spoken_of(["In the first screenshot, what is the total?", "And the tax?", "Is it in euros?"]) == [1]
    assert spoken_of(["In the first screenshot, what is the total?", "And in the last screenshot?", "And the tax?"]) == LATEST
    assert spoken_of(["第一张图的合计是多少？", "第二张图呢？"]) == [2]
    # what a function returned is no question: the agent goes on from the screen as it is, or with what it was asked about
    result = "<tool_response>\n3 files\n</tool_response>"
    assert spoken_of(["Fix the test.", result]) == LATEST and spoken_of([result + "\nAnd now?"]) is None
    assert spoken_of(["Fix the error of the first screenshot.", result]) == [1]
