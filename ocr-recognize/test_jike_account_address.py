import unittest

from ocr_engine import _map_business_card_fields


class JikeAccountAddressTest(unittest.TestCase):
    def test_jike_account_does_not_replace_street(self):
        result = _map_business_card_fields(
            [
                "李娜",
                "即刻号：lina_jike",
                "上海市徐汇区漕溪北路88号",
            ]
        )
        self.assertEqual(result["姓名"], "李娜")
        self.assertEqual(result["地址"], "上海市徐汇区漕溪北路88号")
        self.assertNotEqual(result["地址"], "即刻号：lina_jike")

    def test_jike_account_number_label_does_not_replace_street(self):
        result = _map_business_card_fields(
            [
                "郑洁",
                "即刻号码：jike99",
                "武汉市武昌区中南路1号",
            ]
        )
        self.assertEqual(result["姓名"], "郑洁")
        self.assertEqual(result["地址"], "武汉市武昌区中南路1号")

    def test_company_name_containing_jike_label_does_not_replace_street(self):
        samples = [
            "江苏省即刻号科技有限公司",
            "即刻号科技有限公司",
        ]
        for company in samples:
            with self.subTest(company=company):
                result = _map_business_card_fields(
                    [company, "南京市玄武区中山东路1号"]
                )
                self.assertEqual(result["公司"], company)
                self.assertEqual(result["地址"], "南京市玄武区中山东路1号")

    def test_company_named_after_building_does_not_replace_street(self):
        result = _map_business_card_fields(
            [
                "即刻号大厦有限公司",
                "北京市朝阳区建国路88号",
            ]
        )
        self.assertEqual(result["公司"], "即刻号大厦有限公司")
        self.assertEqual(result["地址"], "北京市朝阳区建国路88号")

    def test_jike_and_street_on_same_line_are_kept(self):
        result = _map_business_card_fields(
            [
                "赵敏",
                "即刻号：lina 南京市中山路88号",
            ]
        )
        self.assertEqual(result["地址"], "即刻号：lina 南京市中山路88号")
        self.assertEqual(result["姓名"], "赵敏")

    def test_street_named_like_jike_label_is_kept(self):
        samples = [
            "即刻号路88号",
            "即刻号巷3号",
            "即刻号18楼",
            "中山路即刻号88号",
        ]
        for street in samples:
            with self.subTest(street=street):
                result = _map_business_card_fields(["陈晨", street])
                self.assertEqual(result["地址"], street)
                self.assertEqual(result["姓名"], "陈晨")

    def test_plain_address_before_jike_line_is_unchanged(self):
        result = _map_business_card_fields(
            [
                "孙悦",
                "地址：北京市朝阳区建国路88号",
                "即刻号：jike99",
            ]
        )
        self.assertEqual(result["地址"], "地址：北京市朝阳区建国路88号")
        self.assertEqual(result["姓名"], "孙悦")

    def test_jike_line_alone_is_not_an_address(self):
        result = _map_business_card_fields(
            [
                "张伟",
                "久协机械有限公司",
                "即刻号：zhangwei",
            ]
        )
        self.assertEqual(result["姓名"], "张伟")
        self.assertEqual(result["公司"], "久协机械有限公司")
        self.assertEqual(result["地址"], "")

    def test_ordinary_card_without_jike_label_is_unchanged(self):
        result = _map_business_card_fields(
            [
                "张三",
                "上海玖协机械有限公司",
                "销售经理",
                "13800138000",
                "021-12345678",
                "上海市静安区南京西路100号",
            ]
        )
        self.assertEqual(result["姓名"], "张三")
        self.assertEqual(result["公司"], "上海玖协机械有限公司")
        self.assertEqual(result["职位"], "销售经理")
        self.assertEqual(result["手机"], "13800138000")
        self.assertEqual(result["座机"], "021-12345678")
        self.assertEqual(result["地址"], "上海市静安区南京西路100号")


if __name__ == "__main__":
    unittest.main()
