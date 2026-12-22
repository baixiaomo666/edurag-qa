from langchain_core.tools import tool
from mysql_qa.db.mysql_client import MySQLClient   # 换成你项目里实际的类名/路径

@tool
def query_score_line(school: str, major: str, year: int) -> str:
    """查询某学校某专业某年的复试分数线和招生人数。
    当用户询问具体院校、专业、年份的分数线、报录比、招生人数时使用。"""
    # 查表 → 拼成一句人话返回
    mysql_client = MySQLClient()

    result = mysql_client.query_score_line(school, major, year)
    if result:
        return result
    else:
        return f"未找到 {school} {major} {year} 的复试分数线和招生人数。"
