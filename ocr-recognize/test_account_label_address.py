import unittest

from ocr_engine import _is_account_label_line, _map_business_card_fields


class AccountLabelAddressTest(unittest.TestCase):
    def test_account_label_does_not_replace_street(self):
        labels = [
            "销售单号：SO20261228001",
            "出货单号：OUT-1001",
            "入仓单号：IN-9",
            "报价单号：QT-8899",
            "询价单号：RFQ-1",
            "请购单号：PR-12",
            "验收单号：YS-5",
            "检验单号：JY-6",
            "质检单号：QC-77",
            "领料单号：ML-3",
            "退料单号：TL-8",
            "缴款单号：PAY-1",
            "汇款单号：RM-2",
            "转账单号：TRX9988",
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

    def test_account_number_label_does_not_replace_street(self):
        labels = [
            "销售单号码：SO99",
            "出货单号码：OUT99",
            "入仓单号码：IN99",
            "报价单号码：QT99",
            "询价单号码：RFQ99",
            "请购单号码：PR99",
            "验收单号码：YS99",
            "检验单号码：JY99",
            "质检单号码：QC99",
            "领料单号码：ML99",
            "退料单号码：TL99",
            "缴款单号码：PAY99",
            "汇款单号码：RM99",
            "转账单号码：TRX99",
        ]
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

    def test_sales_order_label_does_not_replace_title(self):
        result = _map_business_card_fields(
            [
                "李娜",
                "华东贸易有限公司",
                "销售单号：SO20261228001",
                "销售经理",
                "上海市浦东新区世纪大道100号",
            ]
        )
        self.assertEqual(result["姓名"], "李娜")
        self.assertEqual(result["公司"], "华东贸易有限公司")
        self.assertEqual(result["职位"], "销售经理")
        self.assertEqual(result["地址"], "上海市浦东新区世纪大道100号")

    def test_company_name_containing_account_label_does_not_replace_street(self):
        samples = [
            "江苏省销售单号科技有限公司",
            "出货单号科技有限公司",
            "江苏省入仓单号科技有限公司",
            "报价单号科技有限公司",
            "江苏省询价单号科技有限公司",
            "请购单号科技有限公司",
            "江苏省验收单号科技有限公司",
            "检验单号科技有限公司",
            "江苏省质检单号科技有限公司",
            "领料单号科技有限公司",
            "江苏省退料单号科技有限公司",
            "缴款单号科技有限公司",
            "江苏省汇款单号科技有限公司",
            "转账单号科技有限公司",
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
            ("销售单号大厦有限公司", "北京市朝阳区建国路88号"),
            ("出货单号大厦有限公司", "大连市中山区人民路12号"),
            ("入仓单号大厦有限公司", "广州市天河区体育西路1号"),
            ("报价单号大厦有限公司", "深圳市南山区科技园路8号"),
            ("询价单号大厦有限公司", "杭州市西湖区文三路9号"),
            ("请购单号大厦有限公司", "成都市武侯区人民南路4号"),
            ("验收单号大厦有限公司", "南京市鼓楼区中山路88号"),
            ("检验单号大厦有限公司", "苏州市工业园区星湖街8号"),
            ("质检单号大厦有限公司", "武汉市武昌区中南路1号"),
            ("领料单号大厦有限公司", "上海市静安区南京西路100号"),
            ("退料单号大厦有限公司", "青岛市市南区香港中路6号"),
            ("缴款单号大厦有限公司", "无锡市新吴区长江路16号"),
            ("汇款单号大厦有限公司", "宁波市鄞州区宁南路1号"),
            ("转账单号大厦有限公司", "天津市滨海新区第五大街1号"),
        ]
        for company, street in samples:
            with self.subTest(company=company):
                result = _map_business_card_fields([company, street])
                self.assertEqual(result["公司"], company)
                self.assertEqual(result["地址"], street)

    def test_account_and_street_on_same_line_are_kept(self):
        result = _map_business_card_fields(
            [
                "赵敏",
                "销售单号：SO123 南京市中山路88号",
            ]
        )
        self.assertEqual(result["地址"], "销售单号：SO123 南京市中山路88号")
        self.assertEqual(result["姓名"], "赵敏")

        result = _map_business_card_fields(
            [
                "赵敏",
                "转账单号：TRX1 南京市中山路88号",
            ]
        )
        self.assertEqual(result["地址"], "转账单号：TRX1 南京市中山路88号")

    def test_street_named_like_account_label_is_kept(self):
        samples = [
            "销售单号路88号",
            "出货单号巷3号",
            "入仓单号18楼",
            "报价单号弄3号",
            "询价单号路88号",
            "请购单号巷3号",
            "验收单号18楼",
            "检验单号弄3号",
            "质检单号路88号",
            "领料单号巷3号",
            "退料单号18楼",
            "缴款单号弄3号",
            "汇款单号路88号",
            "转账单号巷3号",
            "中山路销售单号88号",
            "中山路出货单号88号",
            "中山路报价单号88号",
            "中山路转账单号88号",
            "南京东路88号",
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
                "销售单号：SO20261228001",
            ]
        )
        self.assertEqual(result["地址"], "地址：北京市朝阳区建国路88号")
        self.assertEqual(result["姓名"], "孙悦")

    def test_account_line_alone_is_not_an_address(self):
        result = _map_business_card_fields(
            [
                "张伟",
                "久协机械有限公司",
                "销售单号：SO20261228001",
            ]
        )
        self.assertEqual(result["姓名"], "张伟")
        self.assertEqual(result["公司"], "久协机械有限公司")
        self.assertEqual(result["地址"], "")
        self.assertEqual(result["职位"], "")

    def test_ordinary_card_without_account_label_is_unchanged(self):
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

    def test_plain_words_without_hao_do_not_skip_street(self):
        samples = [
            ("销售：SO123", "南京市鼓楼区中山路88号"),
            ("出货：OUT123", "苏州市工业园区星湖街8号"),
            ("报价：QT123", "杭州市西湖区文三路9号"),
            ("验收：YS1", "上海市静安区南京西路100号"),
            ("质检：QC1", "北京市朝阳区建国路88号"),
            ("转账：TRX1", "广州市天河区体育西路1号"),
        ]
        for label, street in samples:
            with self.subTest(label=label):
                result = _map_business_card_fields(["张三", label, street])
                self.assertEqual(result["地址"], street)

        result = _map_business_card_fields(
            [
                "李四",
                "销售科技有限公司",
                "南京市玄武区中山东路1号",
            ]
        )
        self.assertEqual(result["公司"], "销售科技有限公司")
        self.assertEqual(result["地址"], "南京市玄武区中山东路1号")

    def test_mailbox_label_is_not_treated_as_account_number(self):
        result = _map_business_card_fields(
            [
                "周琪",
                "邮政信箱号：1234",
            ]
        )
        self.assertEqual(result["地址"], "邮政信箱号：1234")
        self.assertFalse(_is_account_label_line("邮政信箱号：1234"))
        self.assertFalse(_is_account_label_line("信箱号：1234"))

    def test_label_match_requires_full_account_tag(self):
        self.assertFalse(_is_account_label_line("销售：SO123"))
        self.assertFalse(_is_account_label_line("出货：OUT123"))
        self.assertFalse(_is_account_label_line("报价：QT123"))
        self.assertFalse(_is_account_label_line("验收：YS1"))
        self.assertFalse(_is_account_label_line("质检：QC1"))
        self.assertFalse(_is_account_label_line("转账：TRX1"))
        self.assertFalse(_is_account_label_line("南京东路88号"))
        self.assertFalse(_is_account_label_line("信箱号：1234"))
        self.assertTrue(_is_account_label_line("销售单号：SO20261228001"))
        self.assertTrue(_is_account_label_line("出货单号：OUT-1001"))
        self.assertTrue(_is_account_label_line("入仓单号：IN-9"))
        self.assertTrue(_is_account_label_line("报价单号：QT-8899"))
        self.assertTrue(_is_account_label_line("询价单号：RFQ-1"))
        self.assertTrue(_is_account_label_line("请购单号：PR-12"))
        self.assertTrue(_is_account_label_line("验收单号：YS-5"))
        self.assertTrue(_is_account_label_line("检验单号：JY-6"))
        self.assertTrue(_is_account_label_line("质检单号：QC-77"))
        self.assertTrue(_is_account_label_line("领料单号：ML-3"))
        self.assertTrue(_is_account_label_line("退料单号：TL-8"))
        self.assertTrue(_is_account_label_line("缴款单号：PAY-1"))
        self.assertTrue(_is_account_label_line("汇款单号：RM-2"))
        self.assertTrue(_is_account_label_line("转账单号：TRX9988"))
        self.assertTrue(_is_account_label_line("销售单号码：SO99"))
        self.assertTrue(_is_account_label_line("转账单号码：TRX99"))

    def test_nanjing_east_road_is_kept(self):
        result = _map_business_card_fields(
            [
                "何四",
                "南京东路88号",
            ]
        )
        self.assertEqual(result["地址"], "南京东路88号")


if __name__ == "__main__":
    unittest.main()
