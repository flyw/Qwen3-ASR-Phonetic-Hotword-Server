import pypinyin
from difflib import SequenceMatcher
import re

def char_pinyin(c):
    """获取单个字符的拼音，保留英文和数字"""
    if not c.strip(): return ""
    # 使用 pypinyin 获取拼音
    py_list = pypinyin.pinyin(c, style=pypinyin.Style.NORMAL, errors='default')
    p = py_list[0][0]
    # 清理非字母数字字符并转小写
    return re.sub(r'[^a-zA-Z0-9]', '', p).lower()

class PhoneticAEC:
    """基于字符级拼音锚点对齐的 ASR 自动纠错拦截器 (工业级精准版)"""
    
    def __init__(self, hotwords, threshold=0.72):
        """
        :param hotwords: 热词列表
        :param threshold: 综合评分阈值
        """
        self.threshold = threshold
        self.hotwords_data = []
        for hw in hotwords:
            hw = hw.strip()
            if not hw: continue
            # 将热词拆解为单个字符及其拼音
            # 注意：处理中英文混合，如 "i站"
            hw_chars = list(hw)
            hw_pys = [char_pinyin(c) for c in hw_chars if c.strip()]
            self.hotwords_data.append({
                "original": hw,
                "pys": hw_pys,
                "combined_py": "".join(hw_pys),
                "first_py": hw_pys[0] if hw_pys else "",
                "last_py": hw_pys[-1] if hw_pys else ""
            })
            
    def correct(self, text):
        """对文本进行全量锚点扫描，寻找最优匹配区间进行替换"""
        if not text or not self.hotwords_data:
            return text
            
        text_chars = list(text)
        text_pys = [char_pinyin(c) for c in text_chars]
        
        # 存储所有潜在的替换任务
        all_candidates = []
        
        for hw in self.hotwords_data:
            target_py = hw["combined_py"]
            target_len = len(hw["pys"])
            if target_len == 0: continue
            
            # 地毯式滑动搜索
            for start in range(len(text_pys)):
                # 窗口大小限制：允许字数偏差 (通常 ASR 错误字数偏差在 2 以内)
                # min_len 为 target_len - 2, max_len 为 target_len + 2
                for end in range(start + max(1, target_len - 2), min(len(text_pys), start + target_len + 3) + 1):
                    candidate_py_list = text_pys[start:end]
                    candidate_py = "".join(candidate_py_list)
                    if not candidate_py: continue
                    
                    # 1. 基础拼音相似度 (编辑距离)
                    base_ratio = SequenceMatcher(None, candidate_py, target_py).ratio()
                    
                    # 2. 锚点加成逻辑 (首尾音节一致性)
                    # ASR 错误中，词的开头和结尾通常比中间更稳
                    first_match = 1.0 if text_pys[start] == hw["first_py"] else 0.0
                    last_match = 1.0 if text_pys[end-1] == hw["last_py"] else 0.0
                    
                    # 3. 综合评分 (权重可调)
                    # 赋予首尾匹配极高的权重，防止“吞掉”周围不相关的字
                    score = (base_ratio * 0.6) + (first_match * 0.2) + (last_match * 0.2)
                    
                    # 4. 长度惩罚 (防止短词匹配到长句)
                    len_diff = abs((end - start) - target_len)
                    score -= (len_diff * 0.05)
                    
                    if score >= self.threshold:
                        all_candidates.append({
                            "start": start,
                            "end": end,
                            "text": "".join(text_chars[start:end]),
                            "new_text": hw["original"],
                            "score": score
                        })
        
        # 按照分数从高到低排序，处理重叠区域
        all_candidates.sort(key=lambda x: x["score"], reverse=True)
        
        final_replacements = []
        occupied = [False] * len(text_chars)
        
        for cand in all_candidates:
            # 检查该区间是否已被更高分的匹配占用
            if not any(occupied[cand["start"]:cand["end"]]):
                for k in range(cand["start"], cand["end"]):
                    occupied[k] = True
                final_replacements.append(cand)
        
        # 执行替换 (必须从后往前替换，否则索引会失效)
        final_replacements.sort(key=lambda x: x["start"], reverse=True)
        
        result_str = text
        for r in final_replacements:
            print(f"[AEC锚点拦截] 修正: '{r['text']}' -> '{r['new_text']}' (综合得分: {r['score']:.2f})")
            result_str = result_str[:r["start"]] + r["new_text"] + result_str[r["end"]:]
            
        return result_str

if __name__ == "__main__":
    # 测试集
    aec = PhoneticAEC(["科技园i站", "华为", "人工智能"])
    test_cases = [
        "大家好，我是科检爱站的员工，欢迎来到科检爱站。",
        "一站式服务中心科检爱站为您服务。",
        "这封信是人供智囊写的。"
    ]
    for tc in test_cases:
        print(f"输入: {tc}")
        print(f"输出: {aec.correct(tc)}\n")
