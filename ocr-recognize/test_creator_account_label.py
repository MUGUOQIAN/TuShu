import unittest

from ocr_engine import _map_business_card_fields


class CreatorAccountLabelTest(unittest.TestCase):
    def test_zhihu_id_does_not_replace_street(self):
        result = _map_business_card_fields(
            [
                "李娜",
                "内容总监",
                "久协文化有限公司",
                "知乎号：lina_zhihu",
                "手机：13800138000",
                "上海市徐汇区漕溪北路88号",
                "lina@jiuxie.com",
            ]
        )
        self.assertEqual(result["姓名"], "李娜")
        self.assertEqual(result["公司"], "久协文化有限公司")
        self.assertEqual(result["职位"], "内容总监")
        self.assertEqual(result["手机"], "13800138000")
        self.assertEqual(result["邮箱"], "lina@jiuxie.com")
        self.assertEqual(result["地址"], "上海市徐汇区漕溪北路88号")

    def test_creator_account_labels_do_not_replace_street(self):
        samples = [
            (["李娜", "知乎号：lina_zhihu", "上海市徐汇区漕溪北路88号"], "上海市徐汇区漕溪北路88号"),
            (["王强", "哔哩哔哩号：12345678", "杭州市西湖区学院路1号"], "杭州市西湖区学院路1号"),
            (["赵敏", "知乎号码：zhihu88", "北京市海淀区中关村大街1号"], "北京市海淀区中关村大街1号"),
        ]
        for chunks, street in samples:
            with self.subTest(chunks=chunks):
                result = _map_business_card_fields(chunks)
                self.assertEqual(result["地址"], street)
                self.assertEqual(result["姓名"], chunks[0])
                self.assertNotEqual(result["地址"], chunks[1])

    def test_company_name_containing_creator_label_does_not_replace_street(self):
        samples = [
            "江苏省知乎号科技有限公司",
            "江苏省哔哩哔哩号科技有限公司",
        ]
        for company in samples:
            with self.subTest(company=company):
                result = _map_business_card_fields(
                    [company, "南京市玄武区中山东路1号"]
                )
                self.assertEqual(result["公司"], company)
                self.assertEqual(result["地址"], "南京市玄武区中山东路1号")

    def test_company_named_after_building_does_not_replace_street(self):
        samples = [
            "知乎号大厦有限公司",
            "哔哩哔哩号大厦有限公司",
        ]
        for company in samples:
            with self.subTest(company=company):
                result = _map_business_card_fields(
                    [company, "北京市朝阳区建国路88号"]
                )
                self.assertEqual(result["公司"], company)
                self.assertEqual(result["地址"], "北京市朝阳区建国路88号")

    def test_account_and_street_on_same_line_are_kept(self):
        result = _map_business_card_fields(
            [
                "赵敏",
                "知乎号：lina 南京市中山路88号",
            ]
        )
        self.assertEqual(result["地址"], "知乎号：lina 南京市中山路88号")
        self.assertEqual(result["姓名"], "赵敏")

    def test_street_named_like_creator_label_is_kept(self):
        samples = [
            "知乎号路88号",
            "哔哩哔哩号路88号",
        ]
        for street in samples:
            with self.subTest(street=street):
                result = _map_business_card_fields(["陈晨", street])
                self.assertEqual(result["地址"], street)
                self.assertEqual(result["姓名"], "陈晨")

    def test_plain_address_before_creator_line_is_unchanged(self):
        result = _map_business_card_fields(
            [
                "孙悦",
                "地址：北京市朝阳区建国路88号",
                "哔哩哔哩号：bili99",
            ]
        )
        self.assertEqual(result["地址"], "地址：北京市朝阳区建国路88号")

    def test_creator_line_alone_is_not_an_address(self):
        result = _map_business_card_fields(
            [
                "张伟",
                "久协机械有限公司",
                "知乎号：zhangwei",
            ]
        )
        self.assertEqual(result["姓名"], "张伟")
        self.assertEqual(result["公司"], "久协机械有限公司")
        self.assertEqual(result["地址"], "")


if __name__ == "__main__":
    unittest.main()
