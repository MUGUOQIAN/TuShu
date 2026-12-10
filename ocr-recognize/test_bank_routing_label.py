import unittest

from ocr_engine import _map_business_card_fields


class BankRoutingLabelTest(unittest.TestCase):
    def test_cnaps_line_does_not_replace_street(self):
        result = _map_business_card_fields(
            [
                "张伟",
                "销售经理",
                "上海云启科技有限公司",
                "联行号：102301000015",
                "手机：13800138000",
                "南京市中山路88号",
                "zhangwei@yunqi.com",
            ]
        )
        self.assertEqual(result["姓名"], "张伟")
        self.assertEqual(result["公司"], "上海云启科技有限公司")
        self.assertEqual(result["职位"], "销售经理")
        self.assertEqual(result["手机"], "13800138000")
        self.assertEqual(result["邮箱"], "zhangwei@yunqi.com")
        self.assertEqual(result["地址"], "南京市中山路88号")

    def test_routing_labels_do_not_replace_street(self):
        samples = [
            (["李娜", "大额行号：102301000015", "杭州市西湖区文三路100号"], "杭州市西湖区文三路100号"),
            (["王强", "超网行号：102301000015", "北京市海淀区中关村大街1号"], "北京市海淀区中关村大街1号"),
            (["赵敏", "超级网银行号：102301000015", "广州市天河区体育西路1号"], "广州市天河区体育西路1号"),
            (["陈晨", "支付行号：102301000015", "深圳市南山区科技园路1号"], "深圳市南山区科技园路1号"),
            (["周洋", "支付系统行号：102301000015", "成都市武侯区人民南路1号"], "成都市武侯区人民南路1号"),
            (["吴迪", "大额支付系统行号：102301000015", "武汉市武昌区中南路1号"], "武汉市武昌区中南路1号"),
            (["孙磊", "开户行行号：102301000015", "西安市雁塔区科技路1号"], "西安市雁塔区科技路1号"),
            (["郑凯", "网上银行号：102301000015", "重庆市渝中区解放碑1号"], "重庆市渝中区解放碑1号"),
            (["冯雪", "电子联行号：102301000015", "天津市和平区南京路1号"], "天津市和平区南京路1号"),
        ]
        for chunks, street in samples:
            with self.subTest(chunks=chunks):
                result = _map_business_card_fields(chunks)
                self.assertEqual(result["地址"], street)
                self.assertEqual(result["姓名"], chunks[0])

    def test_company_name_containing_routing_label_does_not_replace_street(self):
        result = _map_business_card_fields(
            [
                "江苏省联行号科技有限公司",
                "南京市玄武区中山东路1号",
            ]
        )
        self.assertEqual(result["公司"], "江苏省联行号科技有限公司")
        self.assertEqual(result["地址"], "南京市玄武区中山东路1号")

    def test_company_named_after_building_does_not_replace_street(self):
        result = _map_business_card_fields(
            [
                "支付行号大厦有限公司",
                "北京市朝阳区建国路88号",
            ]
        )
        self.assertEqual(result["公司"], "支付行号大厦有限公司")
        self.assertEqual(result["地址"], "北京市朝阳区建国路88号")

    def test_routing_number_and_street_on_same_line_are_kept(self):
        result = _map_business_card_fields(
            [
                "王强",
                "联行号：102301000015 南京市中山路88号",
            ]
        )
        self.assertEqual(result["地址"], "联行号：102301000015 南京市中山路88号")

    def test_street_named_like_routing_label_is_kept(self):
        result = _map_business_card_fields(
            [
                "陈晨",
                "联行号路88号",
            ]
        )
        self.assertEqual(result["地址"], "联行号路88号")

    def test_plain_address_before_routing_line_is_unchanged(self):
        result = _map_business_card_fields(
            [
                "张伟",
                "地址：北京市朝阳区建国路88号",
                "联行号：102301000015",
            ]
        )
        self.assertEqual(result["地址"], "地址：北京市朝阳区建国路88号")

    def test_routing_line_alone_is_not_an_address(self):
        result = _map_business_card_fields(
            [
                "张伟",
                "上海云启科技有限公司",
                "联行号：102301000015",
            ]
        )
        self.assertEqual(result["姓名"], "张伟")
        self.assertEqual(result["公司"], "上海云启科技有限公司")
        self.assertEqual(result["地址"], "")


if __name__ == "__main__":
    unittest.main()
