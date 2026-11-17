# 高分误检核查拼图

验证集 349 张；每个运行取分数 ≥ 0.5 且不算检对的检测（误差标签同 error_breakdown.py），按分数从高到低编号，每类最多 96 张。红 = 该检测，黄 = 同类标注，青 = 他类标注，绿 = 该图检对的同类框；标签为编号、误差标签、分数、与同类标注的最高 IoU。核查时在 fp_review.csv 的 review 栏填：

- A：漏标的该类缺陷
- B：已标，但框的范围不同
- C：不是该类缺陷
- D：看不清

- SQ1 / spatter：分数 ≥ 0.5 的误检 69 个（bg 35，dup 2，grouped 4，loc 28），拼图 69 张 [tiles/SQ1/spatter_fp.png](tiles/SQ1/spatter_fp.png)；有 28 个 70% 以上落在某个同类标注框里，14 个盖住某个同类标注框的 70% 以上
- SQ1 / slag：分数 ≥ 0.5 的误检 201 个（bg 124，dup 2，grouped 2，loc 73），拼图 96 张 [tiles/SQ1/slag_fp.png](tiles/SQ1/slag_fp.png)；有 42 个 70% 以上落在某个同类标注框里，24 个盖住某个同类标注框的 70% 以上
- SQ1 / porosity：分数 ≥ 0.5 的误检 624 个（bg 149，dup 8，grouped 13，loc 454），拼图 96 张 [tiles/SQ1/porosity_fp.png](tiles/SQ1/porosity_fp.png)；有 310 个 70% 以上落在某个同类标注框里，98 个盖住某个同类标注框的 70% 以上
