import unittest

from ocr_engine import _map_business_card_fields


class AccountLabelAddressTest(unittest.TestCase):
    def test_cable_address_does_not_replace_street(self):
        result = _map_business_card_fields(
            [
                "张三",
                "上海机械厂",
                "电报挂号：0456",
                "上海市静安区南京西路100号",
                "电话：021-12345678",
            ]
        )
        self.assertEqual(result["姓名"], "张三")
        self.assertEqual(result["座机"], "021-12345678")
        self.assertEqual(result["地址"], "上海市静安区南京西路100号")

    def test_account_labels_do_not_replace_street(self):
        samples = [
            (["李娜", "豆瓣号：lina_douban", "上海市徐汇区漕溪北路88号"], "上海市徐汇区漕溪北路88号"),
            (["王强", "大鱼号：dayu123", "杭州市西湖区学院路1号"], "杭州市西湖区学院路1号"),
            (["赵敏", "一点号：yidian88", "北京市海淀区中关村大街1号"], "北京市海淀区中关村大街1号"),
            (["陈晨", "即信号：jike1", "南京市玄武区中山东路1号"], "南京市玄武区中山东路1号"),
            (["孙悦", "脉脉号：maimai", "广州市天河区体育西路1号"], "广州市天河区体育西路1号"),
            (["周宁", "电报号：telegram", "成都市武侯区人民南路1号"], "成都市武侯区人民南路1号"),
            (["吴迪", "千牛号：qianniu", "深圳市南山区科技园路1号"], "深圳市南山区科技园路1号"),
            (["郑洁", "豆瓣号码：douban99", "武汉市武昌区中南路1号"], "武汉市武昌区中南路1号"),
        ]
        for chunks, street in samples:
            with self.subTest(chunks=chunks):
                result = _map_business_card_fields(chunks)
                self.assertEqual(result["地址"], street)
                self.assertEqual(result["姓名"], chunks[0])
                self.assertNotEqual(result["地址"], chunks[1])

    def test_company_name_containing_account_label_does_not_replace_street(self):
        samples = [
            "江苏省豆瓣号科技有限公司",
            "江苏省大鱼号科技有限公司",
            "江苏省一点号科技有限公司",
            "江苏省即信号科技有限公司",
            "江苏省脉脉号科技有限公司",
            "江苏省电报号科技有限公司",
            "江苏省千牛号科技有限公司",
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
            "豆瓣号大厦有限公司",
            "脉脉号大厦有限公司",
            "千牛号大厦有限公司",
            "电报号大厦有限公司",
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
                "豆瓣号：lina 南京市中山路88号",
            ]
        )
        self.assertEqual(result["地址"], "豆瓣号：lina 南京市中山路88号")
        self.assertEqual(result["姓名"], "赵敏")

    def test_street_named_like_account_label_is_kept(self):
        samples = [
            "豆瓣号路88号",
            "大鱼号路88号",
            "一点号路88号",
            "即信号路88号",
            "脉脉号路88号",
            "电报号路88号",
            "千牛号路88号",
            "千牛号巷3号",
            "脉脉号18楼",
            "电报挂号路88号",
        ]
        for street in samples:
            with self.subTest(street=street):
                result = _map_business_card_fields(["陈晨", street])
                self.assertEqual(result["地址"], street)
                self.assertEqual(result["姓名"], "陈晨")

    def test_plain_address_before_account_line_is_unchanged(self):
        result = _map_business_card_fields(
            [
                "孙悦",
                "地址：北京市朝阳区建国路88号",
                "脉脉号：maimai99",
            ]
        )
        self.assertEqual(result["地址"], "地址：北京市朝阳区建国路88号")

    def test_account_line_alone_is_not_an_address(self):
        result = _map_business_card_fields(
            [
                "张伟",
                "久协机械有限公司",
                "千牛号：zhangwei",
            ]
        )
        self.assertEqual(result["姓名"], "张伟")
        self.assertEqual(result["公司"], "久协机械有限公司")
        self.assertEqual(result["地址"], "")


if __name__ == "__main__":
    unittest.main()
