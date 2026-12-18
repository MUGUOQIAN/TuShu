import unittest

from ocr_engine import _map_business_card_fields


class ShopAccountAddressTest(unittest.TestCase):
    def test_shop_account_does_not_replace_street(self):
        labels = [
            "淘宝号：shop123",
            "天猫号：tmall88",
            "京东号：jd001",
            "拼多多号：pdd9",
            "闲鱼号：xy77",
            "得物号：dw66",
            "美团号：mt55",
            "饿了么号：eleme1",
            "抖店号：dd100",
        ]
        for label in labels:
            with self.subTest(label=label):
                result = _map_business_card_fields(
                    [
                        "李娜",
                        label,
                        "上海市浦东新区世纪大道100号",
                    ]
                )
                self.assertEqual(result["姓名"], "李娜")
                self.assertEqual(result["地址"], "上海市浦东新区世纪大道100号")
                self.assertNotEqual(result["地址"], label)

    def test_shop_account_number_label_does_not_replace_street(self):
        labels = ["淘宝号码：tb2", "天猫号码：tm9", "抖店号码：dd3"]
        for label in labels:
            with self.subTest(label=label):
                result = _map_business_card_fields(
                    [
                        "郑洁",
                        label,
                        "武汉市武昌区中南路1号",
                    ]
                )
                self.assertEqual(result["姓名"], "郑洁")
                self.assertEqual(result["地址"], "武汉市武昌区中南路1号")

    def test_company_name_containing_shop_label_does_not_replace_street(self):
        samples = [
            "江苏省淘宝号科技有限公司",
            "天猫号科技有限公司",
            "京东号科技有限公司",
            "拼多多号科技有限公司",
            "闲鱼号科技有限公司",
            "得物号科技有限公司",
            "美团号科技有限公司",
            "饿了么号科技有限公司",
            "抖店号科技有限公司",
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
                "得物号大厦有限公司",
                "北京市朝阳区建国路88号",
            ]
        )
        self.assertEqual(result["公司"], "得物号大厦有限公司")
        self.assertEqual(result["地址"], "北京市朝阳区建国路88号")

    def test_shop_account_and_street_on_same_line_are_kept(self):
        result = _map_business_card_fields(
            [
                "赵敏",
                "淘宝号：shop 南京市中山路88号",
            ]
        )
        self.assertEqual(result["地址"], "淘宝号：shop 南京市中山路88号")
        self.assertEqual(result["姓名"], "赵敏")

    def test_street_named_like_shop_label_is_kept(self):
        samples = [
            "淘宝号路88号",
            "美团号巷3号",
            "抖店号18楼",
            "中山路京东号88号",
            "饿了么号街道8号",
            "闲鱼号弄3号",
        ]
        for street in samples:
            with self.subTest(street=street):
                result = _map_business_card_fields(["陈晨", street])
                self.assertEqual(result["地址"], street)
                self.assertEqual(result["姓名"], "陈晨")

    def test_nanjing_east_road_is_not_a_jingdong_account(self):
        result = _map_business_card_fields(
            [
                "李娜",
                "淘宝号：shop123",
                "南京东路88号",
            ]
        )
        self.assertEqual(result["地址"], "南京东路88号")
        self.assertEqual(result["姓名"], "李娜")

    def test_plain_address_before_shop_line_is_unchanged(self):
        result = _map_business_card_fields(
            [
                "孙悦",
                "地址：北京市朝阳区建国路88号",
                "京东号：jd001",
            ]
        )
        self.assertEqual(result["地址"], "地址：北京市朝阳区建国路88号")
        self.assertEqual(result["姓名"], "孙悦")

    def test_shop_line_alone_is_not_an_address(self):
        result = _map_business_card_fields(
            [
                "张伟",
                "久协机械有限公司",
                "拼多多号：pdd9",
            ]
        )
        self.assertEqual(result["姓名"], "张伟")
        self.assertEqual(result["公司"], "久协机械有限公司")
        self.assertEqual(result["地址"], "")

    def test_ordinary_card_without_shop_label_is_unchanged(self):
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
