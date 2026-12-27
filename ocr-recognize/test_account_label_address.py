import unittest

from ocr_engine import _is_account_label_line, _map_business_card_fields


class AccountLabelAddressTest(unittest.TestCase):
    def test_account_label_does_not_replace_street(self):
        labels = [
            "物流单号：SF1234567890",
            "货运单号：YT9876543210",
            "空运单号：AWB123",
            "海运单号：BL999",
            "委托单号：WT001",
            "托运单号：TY001",
            "送货单号：SH001",
            "发货单号：FH001",
            "收货单号：RH001",
            "装货单号：ZH001",
            "拣货单号：JH001",
            "盘点单号：PD001",
            "调拨单号：DB001",
            "退货单号：TH001",
            "维修单号：WX001",
            "服务单号：FW001",
            "任务单号：RW001",
            "派工单号：PG001",
            "结算单号：JS001",
            "对账单号：DZ001",
            "付款单号：FK001",
            "收款单号：SK001",
            "报销单号：BX001",
            "借款单号：JK001",
            "生产单号：SC001",
            "制造单号：ZZ001",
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
            "物流单号码：SF99",
            "货运单号码：YT99",
            "空运单号码：AWB99",
            "海运单号码：BL99",
            "委托单号码：WT99",
            "托运单号码：TY99",
            "送货单号码：SH99",
            "发货单号码：FH99",
            "收货单号码：RH99",
            "装货单号码：ZH99",
            "拣货单号码：JH99",
            "盘点单号码：PD99",
            "调拨单号码：DB99",
            "退货单号码：TH99",
            "维修单号码：WX99",
            "服务单号码：FW99",
            "任务单号码：RW99",
            "派工单号码：PG99",
            "结算单号码：JS99",
            "对账单号码：DZ99",
            "付款单号码：FK99",
            "收款单号码：SK99",
            "报销单号码：BX99",
            "借款单号码：JK99",
            "生产单号码：SC99",
            "制造单号码：ZZ99",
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

    def test_company_name_containing_account_label_does_not_replace_street(self):
        samples = [
            "江苏省物流单号科技有限公司",
            "货运单号科技有限公司",
            "江苏省空运单号科技有限公司",
            "海运单号科技有限公司",
            "江苏省委托单号科技有限公司",
            "托运单号科技有限公司",
            "江苏省送货单号科技有限公司",
            "发货单号科技有限公司",
            "江苏省收货单号科技有限公司",
            "装货单号科技有限公司",
            "江苏省拣货单号科技有限公司",
            "盘点单号科技有限公司",
            "江苏省调拨单号科技有限公司",
            "退货单号科技有限公司",
            "江苏省维修单号科技有限公司",
            "服务单号科技有限公司",
            "江苏省任务单号科技有限公司",
            "派工单号科技有限公司",
            "江苏省结算单号科技有限公司",
            "对账单号科技有限公司",
            "江苏省付款单号科技有限公司",
            "收款单号科技有限公司",
            "江苏省报销单号科技有限公司",
            "借款单号科技有限公司",
            "江苏省生产单号科技有限公司",
            "制造单号科技有限公司",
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
            ("物流单号大厦有限公司", "北京市朝阳区建国路88号"),
            ("货运单号大厦有限公司", "大连市中山区人民路12号"),
            ("空运单号大厦有限公司", "广州市天河区体育西路1号"),
            ("海运单号大厦有限公司", "深圳市南山区科技园路8号"),
            ("委托单号大厦有限公司", "杭州市西湖区文三路9号"),
            ("托运单号大厦有限公司", "成都市武侯区人民南路4号"),
            ("送货单号大厦有限公司", "南京市鼓楼区中山路88号"),
            ("发货单号大厦有限公司", "苏州市工业园区星湖街8号"),
            ("收货单号大厦有限公司", "武汉市武昌区中南路1号"),
            ("装货单号大厦有限公司", "上海市静安区南京西路100号"),
            ("拣货单号大厦有限公司", "青岛市市南区香港中路6号"),
            ("盘点单号大厦有限公司", "无锡市新吴区长江路16号"),
            ("调拨单号大厦有限公司", "宁波市鄞州区宁南路1号"),
            ("退货单号大厦有限公司", "天津市滨海新区第五大街1号"),
            ("维修单号大厦有限公司", "西安市雁塔区高新路1号"),
            ("服务单号大厦有限公司", "重庆市渝中区民族路1号"),
            ("任务单号大厦有限公司", "长沙市岳麓区麓谷大道1号"),
            ("派工单号大厦有限公司", "合肥市蜀山区长江西路1号"),
            ("结算单号大厦有限公司", "厦门市思明区湖滨南路1号"),
            ("对账单号大厦有限公司", "南京市玄武区中山东路1号"),
            ("付款单号大厦有限公司", "北京市朝阳区建国路88号"),
            ("收款单号大厦有限公司", "广州市天河区体育西路1号"),
            ("报销单号大厦有限公司", "杭州市西湖区文三路9号"),
            ("借款单号大厦有限公司", "成都市武侯区人民南路4号"),
            ("生产单号大厦有限公司", "苏州市工业园区星湖街8号"),
            ("制造单号大厦有限公司", "上海市静安区南京西路100号"),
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
                "物流单号：SF123 南京市中山路88号",
            ]
        )
        self.assertEqual(result["地址"], "物流单号：SF123 南京市中山路88号")
        self.assertEqual(result["姓名"], "赵敏")

        result = _map_business_card_fields(
            [
                "赵敏",
                "结算单号：JS1 南京市中山路88号",
            ]
        )
        self.assertEqual(result["地址"], "结算单号：JS1 南京市中山路88号")

    def test_street_named_like_account_label_is_kept(self):
        samples = [
            "物流单号路88号",
            "货运单号巷3号",
            "空运单号18楼",
            "海运单号弄3号",
            "委托单号路88号",
            "托运单号巷3号",
            "送货单号18楼",
            "发货单号弄3号",
            "收货单号路88号",
            "装货单号巷3号",
            "拣货单号18楼",
            "盘点单号弄3号",
            "调拨单号路88号",
            "退货单号巷3号",
            "维修单号18楼",
            "服务单号弄3号",
            "任务单号路88号",
            "派工单号巷3号",
            "结算单号18楼",
            "对账单号弄3号",
            "付款单号路88号",
            "收款单号巷3号",
            "报销单号18楼",
            "借款单号弄3号",
            "生产单号路88号",
            "制造单号巷3号",
            "中山路物流单号88号",
            "中山路货运单号88号",
            "中山路结算单号88号",
            "中山路制造单号88号",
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
                "物流单号：SF1234567890",
            ]
        )
        self.assertEqual(result["地址"], "地址：北京市朝阳区建国路88号")
        self.assertEqual(result["姓名"], "孙悦")

    def test_account_line_alone_is_not_an_address(self):
        result = _map_business_card_fields(
            [
                "张伟",
                "久协机械有限公司",
                "物流单号：SF1234567890",
            ]
        )
        self.assertEqual(result["姓名"], "张伟")
        self.assertEqual(result["公司"], "久协机械有限公司")
        self.assertEqual(result["地址"], "")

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
            ("物流：SF123", "南京市鼓楼区中山路88号"),
            ("货运：YT123", "苏州市工业园区星湖街8号"),
            ("服务：FW123", "杭州市西湖区文三路9号"),
            ("任务：RW1", "上海市静安区南京西路100号"),
            ("生产：SC1", "北京市朝阳区建国路88号"),
            ("制造：ZZ1", "广州市天河区体育西路1号"),
        ]
        for label, street in samples:
            with self.subTest(label=label):
                result = _map_business_card_fields(["张三", label, street])
                self.assertEqual(result["地址"], street)

        result = _map_business_card_fields(
            [
                "李四",
                "物流科技有限公司",
                "南京市玄武区中山东路1号",
            ]
        )
        self.assertEqual(result["公司"], "物流科技有限公司")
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
        self.assertFalse(_is_account_label_line("物流：SF123"))
        self.assertFalse(_is_account_label_line("货运：YT123"))
        self.assertFalse(_is_account_label_line("服务：FW123"))
        self.assertFalse(_is_account_label_line("任务：RW1"))
        self.assertFalse(_is_account_label_line("生产：SC1"))
        self.assertFalse(_is_account_label_line("制造：ZZ1"))
        self.assertFalse(_is_account_label_line("南京东路88号"))
        self.assertFalse(_is_account_label_line("信箱号：1234"))
        self.assertTrue(_is_account_label_line("物流单号：SF1234567890"))
        self.assertTrue(_is_account_label_line("货运单号：YT9876543210"))
        self.assertTrue(_is_account_label_line("空运单号：AWB123"))
        self.assertTrue(_is_account_label_line("海运单号：BL999"))
        self.assertTrue(_is_account_label_line("委托单号：WT001"))
        self.assertTrue(_is_account_label_line("托运单号：TY001"))
        self.assertTrue(_is_account_label_line("送货单号：SH001"))
        self.assertTrue(_is_account_label_line("发货单号：FH001"))
        self.assertTrue(_is_account_label_line("收货单号：RH001"))
        self.assertTrue(_is_account_label_line("装货单号：ZH001"))
        self.assertTrue(_is_account_label_line("拣货单号：JH001"))
        self.assertTrue(_is_account_label_line("盘点单号：PD001"))
        self.assertTrue(_is_account_label_line("调拨单号：DB001"))
        self.assertTrue(_is_account_label_line("退货单号：TH001"))
        self.assertTrue(_is_account_label_line("维修单号：WX001"))
        self.assertTrue(_is_account_label_line("服务单号：FW001"))
        self.assertTrue(_is_account_label_line("任务单号：RW001"))
        self.assertTrue(_is_account_label_line("派工单号：PG001"))
        self.assertTrue(_is_account_label_line("结算单号：JS001"))
        self.assertTrue(_is_account_label_line("对账单号：DZ001"))
        self.assertTrue(_is_account_label_line("付款单号：FK001"))
        self.assertTrue(_is_account_label_line("收款单号：SK001"))
        self.assertTrue(_is_account_label_line("报销单号：BX001"))
        self.assertTrue(_is_account_label_line("借款单号：JK001"))
        self.assertTrue(_is_account_label_line("生产单号：SC001"))
        self.assertTrue(_is_account_label_line("制造单号：ZZ001"))
        self.assertTrue(_is_account_label_line("物流单号码：SF99"))
        self.assertTrue(_is_account_label_line("服务单号码：FW99"))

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
